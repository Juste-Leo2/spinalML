// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.ops

import spinal.core._
import spinal.lib._
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.dtypes.FloatML
import spinalML.tensors.Tensor
import spinalML.utils.MathLUTs

/**
 * Shared integer-narrowing datapath: arithmetic shift right with the
 * elaboration rounding policy, then two's-complement saturation. Single
 * implementation reused by [[RequantizeOp]] and the AvgPool* integer paths so
 * every integer narrowing in the engine rounds identically (test goldens
 * parameterize one semantics, not a per-op copy).
 */
object RequantizeMath {

  /**
   * SInt narrowing: RNE (guard + sticky, tie-to-even) or legacy truncation,
   * then clamp to the `outWidth` two's-complement range.
   *
   * RNE on an arithmetic shift: truncated = floor(x / 2^shift), guard = dropped
   * bit shift-1, sticky = OR of dropped bits shift-2..0, lsb = LSB of the kept
   * result. Round-up on tie goes to even.
   */
  def shiftSaturate(value: SInt, shift: Int, outWidth: Int, rounding: RoundingMode): SInt = {
    val inW = value.getWidth
    val shifted: SInt = if (rounding == RoundingMode.Truncate || shift <= 0) {
      (value >> shift).resize(inW)
    } else {
      val truncated = (value >> shift).resize(inW)
      if (shift >= inW) {
        // All magnitude bits dropped: |value| / 2^shift <= 1/2 (tie only for
        // Int.MinValue when shift == inW), so RNE always rounds to 0 (ties to
        // even). NOT `truncated`, whose floor is -1 for any negative input.
        S(0, inW bits)
      } else {
        val guard = value(shift - 1)
        val sticky: Bool = if (shift >= 2) (value(shift - 2 downto 0) =/= 0) else False
        val lsb = truncated(0)
        val roundUp = guard && (sticky || lsb)
        (truncated + Mux(roundUp, S(1, inW bits), S(0, inW bits))).resize(inW)
      }
    }

    val maxVal = (1 << (outWidth - 1)) - 1
    val minVal = -(1 << (outWidth - 1))

    val saturated = Mux(shifted > maxVal, S(maxVal, inW bits),
      Mux(shifted < minVal, S(minVal, inW bits),
        shifted))
    saturated.resize(outWidth)
  }

  /**
   * UInt narrowing: same RNE/truncation policy, no saturation. The only
   * current user is AvgPool, whose window average is mathematically bounded by
   * the input range, so a clamp would be dead logic. `shift < value.getWidth`
   * always holds there (accumulator width is `w + shift`).
   */
  def shiftRound(value: UInt, shift: Int, outWidth: Int, rounding: RoundingMode): UInt = {
    require(shift >= 0 && shift < value.getWidth,
      s"RequantizeMath.shiftRound expects 0 <= shift < input width, got shift=$shift width=${value.getWidth}")
    val inW = value.getWidth
    val shifted: UInt = if (rounding == RoundingMode.Truncate || shift == 0) {
      (value >> shift).resize(inW)
    } else {
      val truncated = (value >> shift).resize(inW)
      val guard = value(shift - 1)
      val sticky: Bool = if (shift >= 2) (value(shift - 2 downto 0) =/= 0) else False
      val roundUp = guard && (sticky || truncated(0))
      (truncated + Mux(roundUp, U(1, inW bits), U(0, inW bits))).resize(inW)
    }
    shifted.resize(outWidth)
  }

  /**
   * Compile-time reciprocal multiply-shift constants for dividing an integer
   * accumulator by a static positive constant `divisor` without a HW divider.
   *
   * When `isPow2(divisor)`, `isPow2 = true`, `mul = 1`, `shift = log2Up(divisor)`
   * so callers stay on the zero-DSP pure-shift path. Otherwise `mul` and `shift`
   * satisfy `2^shift >= 2 * divisor * maxAbsValue`, guaranteeing exact rounding
   * to `acc / divisor` for every odd `divisor` and bit-exact parity between RTL
   * and `ModelReplica` for all `divisor`.
   */
  case class ReciprocalParams(mul: BigInt, shift: Int, isPow2: Boolean) {
    def mulBits: Int = if (isPow2) 1 else (mul.bitLength max 1)
  }

  def reciprocalParams(
    divisor: Int,
    maxAbsValue: BigInt,
    rounding: RoundingMode = RoundingConfig.current
  ): ReciprocalParams = {
    require(divisor >= 1, s"RequantizeMath.reciprocalParams expects divisor >= 1, got $divisor")
    if (spinal.core.isPow2(divisor)) {
      ReciprocalParams(BigInt(1), log2Up(divisor), isPow2 = true)
    } else {
      val target = BigInt(2) * BigInt(divisor) * (maxAbsValue max BigInt(1))
      var shift = 1
      while ((BigInt(1) << shift) < target) {
        shift += 1
      }
      val pow = BigInt(1) << shift
      val mul =
        if (rounding == RoundingMode.Truncate) (pow + BigInt(divisor) - 1) / BigInt(divisor)
        else (pow + BigInt(divisor / 2)) / BigInt(divisor)
      ReciprocalParams(mul, shift, isPow2 = false)
    }
  }

  /** Pure-Scala mirror of integer constant division used by `LayerReplicas`/`FoldedReplica`. */
  def divByConstScalar(
    value: Long,
    divisor: Int,
    maxAbsValue: BigInt,
    rounding: RoundingMode = RoundingConfig.current
  ): Long = {
    val p = reciprocalParams(divisor, maxAbsValue, rounding)
    if (p.isPow2) {
      val sh = p.shift
      if (sh <= 0) value
      else if (rounding == RoundingMode.Truncate) value >> sh
      else {
        val truncated = value >> sh
        val rem = value - (truncated << sh)
        val half = 1L << (sh - 1)
        if (rem > half || (rem == half && (truncated & 1L) != 0)) truncated + 1L else truncated
      }
    } else if (rounding == RoundingMode.Truncate && value < 0) {
      val mag = -BigInt(value)
      -((mag * p.mul) >> p.shift).toLong
    } else {
      val prod = BigInt(value) * p.mul
      val sh = p.shift
      if (rounding == RoundingMode.Truncate) {
        (prod >> sh).toLong
      } else {
        val truncated = prod >> sh
        val rem = prod - (truncated << sh)
        val half = BigInt(1) << (sh - 1)
        val up = rem > half || (rem == half && (truncated & 1) != 0)
        (if (up) truncated + 1 else truncated).toLong
      }
    }
  }

  /**
   * Signed division by a static positive constant `divisor`, saturating to
   * `outWidth` two's-complement bits. Preserves the pure-shift path when
   * `isPow2(divisor)`.
   */
  def divByConstSInt(value: SInt, divisor: Int, outWidth: Int, rounding: RoundingMode): SInt = {
    val inW = value.getWidth
    val maxAbs = BigInt(1) << (inW - 1)
    val p = reciprocalParams(divisor, maxAbs, rounding)
    if (p.isPow2) {
      shiftSaturate(value, p.shift, outWidth, rounding)
    } else if (rounding == RoundingMode.Truncate) {
      val mulW = p.mulBits + 1
      val mag = value.abs.resize(inW)
      val prodMag = (mag * U(p.mul, p.mulBits bits)).resize(inW + mulW)
      val qMag = (prodMag >> p.shift).resize(inW)
      val q = Mux(value.msb, -qMag.intoSInt, qMag.intoSInt).resize(inW)
      val maxVal = (1 << (outWidth - 1)) - 1
      val minVal = -(1 << (outWidth - 1))
      Mux(q > maxVal, S(maxVal, inW bits), Mux(q < minVal, S(minVal, inW bits), q)).resize(outWidth)
    } else {
      val mulW = p.mulBits + 1
      val prod = (value * S(p.mul, mulW bits)).resize(inW + mulW)
      shiftSaturate(prod, p.shift, outWidth, rounding)
    }
  }

  /**
   * Unsigned division by a static positive constant `divisor`. Preserves the
   * pure-shift path when `isPow2(divisor)`.
   */
  def divByConstUInt(value: UInt, divisor: Int, outWidth: Int, rounding: RoundingMode): UInt = {
    val inW = value.getWidth
    val maxAbs = (BigInt(1) << inW) - 1
    val p = reciprocalParams(divisor, maxAbs, rounding)
    if (p.isPow2) {
      shiftRound(value, p.shift, outWidth, rounding)
    } else {
      val mulW = p.mulBits
      val prod = (value * U(p.mul, mulW bits)).resize(inW + mulW)
      shiftRound(prod, p.shift, outWidth, rounding)
    }
  }

  /** Raw bit encoding of `1.0 / divisor` in the given `FloatML` format. */
  def floatInvBits(divisor: Int, expBits: Int, mantBits: Int): BigInt = {
    require(divisor >= 1, s"RequantizeMath.floatInvBits expects divisor >= 1, got $divisor")
    MathLUTs.floatEncodeFn(expBits, mantBits)(1.0 / divisor.toDouble)
  }

  /** Elaborated `FloatML` constant equal to `1.0 / divisor`. */
  def floatInvConst(divisor: Int, expBits: Int, mantBits: Int): FloatML = {
    val c = FloatML(expBits, mantBits)
    c.assignFromBits(B(floatInvBits(divisor, expBits, mantBits), (1 + expBits + mantBits) bits))
    c
  }
}

/**
 * RequantizeOp: Shifts and saturates values from a larger accumulator type (e.g. I32)
 * to a smaller target type (e.g. I8 or I16).
 *
 * @param rounding elaboration-only rounding policy (RNE by default, Truncate =
 *                 legacy bit-exact). In Truncate mode the RNE datapath is not
 *                 elaborated (0 LUT added).
 */
case class RequantizeOp[TIn <: Data, TOut <: Data](
  dataTypeIn: HardType[TIn],
  dataTypeOut: HardType[TOut],
  shape: Seq[Int],
  lanes: Int,
  shift: Int,
  rounding: RoundingMode = RoundingConfig.current
) extends Component {

  val io = new Bundle {
    val a = slave(Tensor(dataTypeIn, shape, lanes))
    val c = master(Tensor(dataTypeOut, shape, lanes))
  }

  io.c.stream.arbitrationFrom(io.a.stream)

  for (i <- 0 until lanes) {
    (io.a.stream.payload(i), io.c.stream.payload(i)) match {
      case (valIn: SInt, valOut: SInt) =>
        io.c.stream.payload(i).assignFrom(
          RequantizeMath.shiftSaturate(valIn, shift, valOut.getWidth, rounding))

      case _ =>
        throw new Exception("RequantizeOp currently only supports SInt -> SInt conversions.")
    }
  }
}

object requantize {
  def apply[TIn <: Data, TOut <: Data](
    a: Tensor[TIn],
    dataTypeOut: HardType[TOut],
    shift: Int
  ): Tensor[TOut] =
    apply(a, dataTypeOut, shift, RoundingConfig.current)

  def apply[TIn <: Data, TOut <: Data](
    a: Tensor[TIn],
    dataTypeOut: HardType[TOut],
    shift: Int,
    rounding: RoundingMode
  ): Tensor[TOut] = {
    val comp = RequantizeOp(a.dataType, dataTypeOut, a.shape, a.lanes, shift, rounding)
    comp.io.a <> a
    comp.io.c
  }
}
