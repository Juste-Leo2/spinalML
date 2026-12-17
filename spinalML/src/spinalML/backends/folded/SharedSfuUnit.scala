// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.activations.QuantActivation
import spinalML.dtypes.FloatML
import spinalML.utils.MathLUTs

/** Non-linear special functions supported by [[SharedSfuUnit]]. */
sealed trait SfuFunc
object SfuFunc {
  case object Exp        extends SfuFunc
  case object Log        extends SfuFunc
  case object Reciprocal extends SfuFunc
  case object Rsqrt      extends SfuFunc
  case object Sqrt       extends SfuFunc
  case object Sigmoid    extends SfuFunc
  case object Tanh       extends SfuFunc
}

/**
 * Elaboration-time configuration for [[SharedSfuUnit]].
 *
 * Unused functions are completely omitted from the multi-page BSRAM and its
 * algebraic exponent datapath.
 */
case class SharedSfuConfig(
  vecLanes: Int = 1,
  enabledFuncs: Seq[SfuFunc] = Seq(SfuFunc.Exp, SfuFunc.Reciprocal),
  logBase: Double = Math.E,
  sigmoidInputScale: Double = 1.0,
  sigmoidInputZeroPoint: Int = 0,
  tanhInputScale: Double = 1.0,
  tanhInputZeroPoint: Int = 0,
  rounding: RoundingMode = RoundingConfig.current
) {
  require(vecLanes >= 1, "SharedSfuConfig: vecLanes must be >= 1")
  require(enabledFuncs.nonEmpty, "SharedSfuConfig: enabledFuncs must be non-empty")

  val funcs: Seq[SfuFunc] = enabledFuncs.distinct
  val funcIdW: Int        = log2Up(funcs.length max 2)

  def funcIndex(f: SfuFunc): Int = {
    val idx = funcs.indexOf(f)
    require(idx >= 0, s"Function $f is not enabled in SharedSfuConfig (${funcs.mkString(",")})")
    idx
  }

  def has(f: SfuFunc): Boolean = funcs.contains(f)
}

/**
 * Unified Special Function Unit backed by ONE multi-page synchronous BSRAM per lane.
 *
 * - For `bitWidth <= 8` (`I8`, `U8`, `FP8_E4M3`): packs all enabled 256-entry LUT pages into
 *   a single `Mem.readSync` (`funcId ## code`), sharing 1 BSRAM across up to 8 functions on GW2A.
 *   Bit-exact with `ExpOp`, `LogOp`, `ReciprocalOp`, `RsqrtOp`, `SqrtOp`, and TFLite `SigmoidOp`/`TanhOp`.
 * - For `FloatML` with `bitWidth > 8` (`BF16`, `FP16`): runs Algebraic Separation (`Alg+LUT`)
 *   sharing 1 multi-page mantissa BSRAM across `Exp`, `Log`, `Reciprocal`, `Rsqrt`, and `Sqrt`.
 */
case class SharedSfuUnit[T <: Data](
  dataType: HardType[T],
  cfg: SharedSfuConfig
) extends Component {

  private val lanes    = cfg.vecLanes
  private val bitWidth = dataType.getBitsWidth
  private val isFloat  = dataType().isInstanceOf[FloatML]

  val io = new Bundle {
    val funcId = spinal.core.in(UInt(cfg.funcIdW bits))
    val in     = slave(Stream(Vec(dataType, lanes)))
    val out    = master(Stream(Vec(dataType, lanes)))
  }

  private def buildLut8Content(f: SfuFunc): Seq[Bits] = {
    val isSigned = dataType().isInstanceOf[SInt]
    val states   = 1 << bitWidth

    if (!isFloat && (f == SfuFunc.Sigmoid || f == SfuFunc.Tanh)) {
      val (inScale, inZp, outScale, outZp, fn): (Double, Int, Double, Int, Double => Double) = f match {
        case SfuFunc.Sigmoid =>
          (cfg.sigmoidInputScale, cfg.sigmoidInputZeroPoint,
            QuantActivation.logisticOutputScale, QuantActivation.logisticOutputZeroPoint(isSigned),
            (x: Double) => 1.0 / (1.0 + Math.exp(-x)))
        case SfuFunc.Tanh =>
          (cfg.tanhInputScale, cfg.tanhInputZeroPoint,
            QuantActivation.tanhOutputScale, QuantActivation.tanhOutputZeroPoint(isSigned),
            (x: Double) => Math.tanh(x))
        case _ => (1.0, 0, 1.0, 0, (x: Double) => x)
      }
      val valFn = if (isSigned) MathLUTs.intValFn(bitWidth) else MathLUTs.uintValFn(bitWidth)
      val encFn = if (isSigned) MathLUTs.intEncodeFn(bitWidth, cfg.rounding)
                  else MathLUTs.uintEncodeFn(bitWidth, cfg.rounding)
      for (i <- 0 until states) yield {
        val q = valFn(i)
        val y = fn((q - inZp) * inScale) / outScale + outZp
        B(encFn(y), bitWidth bits)
      }
    } else {
      val (valFn, encFn) = if (isFloat) {
        val ft = dataType().asInstanceOf[FloatML]
        (MathLUTs.floatValFn(ft.expBits, ft.mantBits), MathLUTs.floatEncodeFn(ft.expBits, ft.mantBits, cfg.rounding))
      } else {
        (if (isSigned) MathLUTs.intValFn(bitWidth) else MathLUTs.uintValFn(bitWidth),
         if (isSigned) MathLUTs.intEncodeFn(bitWidth, cfg.rounding) else MathLUTs.uintEncodeFn(bitWidth, cfg.rounding))
      }
      val mathFn: Double => Double = f match {
        case SfuFunc.Exp        => Math.exp
        case SfuFunc.Log        => (x: Double) => if (x <= 0.0) 0.0 else Math.log(x) / Math.log(cfg.logBase)
        case SfuFunc.Reciprocal => (x: Double) => 1.0 / (x + (if (x >= 0.0) 1e-9 else -1e-9))
        case SfuFunc.Rsqrt      => (x: Double) => if (x < 0.0) 0.0 else 1.0 / Math.sqrt(x + 1e-9)
        case SfuFunc.Sqrt       => (x: Double) => if (x < 0.0) 0.0 else Math.sqrt(x)
        case SfuFunc.Sigmoid    => (x: Double) => 1.0 / (1.0 + Math.exp(-x))
        case SfuFunc.Tanh       => Math.tanh
      }
      for (i <- 0 until states) yield B(encFn(mathFn(valFn(i))), bitWidth bits)
    }
  }

  if (bitWidth <= 8) {
    // 1 multi-page BSRAM per lane: page = funcId, offset = raw byte
    val romContent = cfg.funcs.flatMap(buildLut8Content)
    val pageAddrW  = log2Up(cfg.funcs.length) + bitWidth
    val roms       = Seq.fill(lanes)(Mem(Bits(bitWidth bits), initialContent = romContent))

    val outValid   = RegInit(False)
    val stepReady  = io.out.ready || !outValid
    io.in.ready   := stepReady
    when(stepReady) {
      outValid := io.in.valid
    }

    val outPayload = Vec(dataType, lanes)
    for (l <- 0 until lanes) {
      val code = io.in.payload(l).asBits.asUInt
      val addr = if (cfg.funcs.length == 1) code else (io.funcId.resize(log2Up(cfg.funcs.length)) ## code).asUInt.resize(pageAddrW)
      val rd   = roms(l).readSync(addr, enable = stepReady)
      outPayload(l).assignFromBits(rd)
    }

    io.out.valid   := outValid
    io.out.payload := outPayload

  } else if (isFloat) {
    // Algebraic Separation (Alg+LUT) for FloatML > 8 bits (e.g. BF16) backed by 1 multi-page BSRAM per lane
    val fType    = dataType().asInstanceOf[FloatML]
    val expBits  = fType.expBits
    val mantBits = fType.mantBits
    val bias     = fType.bias

    val algFuncs = cfg.funcs.filter {
      case SfuFunc.Sigmoid | SfuFunc.Tanh => false
      case _                               => true
    }
    require(algFuncs.nonEmpty, "FloatML > 8b SharedSfuUnit expects Exp/Log/Reciprocal/Rsqrt/Sqrt")

    val expLutBits   = 8
    val maxIdxBits   = (mantBits + 1) max expLutBits
    val pageSize     = 1 << maxIdxBits
    val romEntryBits = (mantBits + 1) max 8
    val algPageIdxW  = log2Up(algFuncs.length)
    val romAddrW     = algPageIdxW + maxIdxBits

    def algFuncIndex(f: SfuFunc): Int = algFuncs.indexOf(f)

    def roundMant(frac: Double, outBits: Int): Int =
      (if (cfg.rounding == RoundingMode.Rne) MathLUTs.roundRNE(frac * (1 << outBits))
       else Math.round(frac * (1 << outBits))).toInt

    // Build unified multi-page mantissa ROM (aligned to `pageSize` per algebraic function)
    val algRomContent = algFuncs.flatMap {
      case SfuFunc.Exp =>
        val states = 1 << expLutBits
        for (idx <- 0 until pageSize) yield {
          if (idx < states) {
            val y   = Math.pow(2.0, idx.toDouble / states)
            val m   = roundMant(y - 1.0, mantBits)
            val enc = if (m >= (1 << mantBits)) (1 << mantBits) - 1 else m
            B(enc, romEntryBits bits)
          } else B(0, romEntryBits bits)
        }
      case SfuFunc.Reciprocal =>
        val states = 1 << mantBits
        for (idx <- 0 until pageSize) yield {
          if (idx < states) {
            val x   = 1.0 + idx.toDouble / states
            val y   = if (x == 1.0) 1.0 else (2.0 / x)
            val m   = roundMant(y - 1.0, mantBits)
            val enc = if (m >= states) states - 1 else m
            B(enc, romEntryBits bits)
          } else B(0, romEntryBits bits)
        }
      case SfuFunc.Rsqrt =>
        val states = 1 << (mantBits + 1)
        for (idx <- 0 until pageSize) yield {
          if (idx < states) {
            val p     = (idx >> mantBits) & 1
            val mInt  = idx & ((1 << mantBits) - 1)
            val x     = (1.0 + mInt.toDouble / (1 << mantBits)) * (if (p == 1) 2.0 else 1.0)
            val y     = 1.0 / Math.sqrt(x)
            var eAdj  = if (y == 1.0) 0 else -1
            val mFrac = if (y == 1.0) 0.0 else (y * 2.0 - 1.0)
            var mOut  = roundMant(mFrac, mantBits)
            if (mOut >= (1 << mantBits)) { mOut = 0; eAdj += 1 }
            val adjBit = if (eAdj == 0) 0 else 1
            B((adjBit << mantBits) | mOut, romEntryBits bits)
          } else B(0, romEntryBits bits)
        }
      case SfuFunc.Sqrt =>
        val states = 1 << (mantBits + 1)
        for (idx <- 0 until pageSize) yield {
          if (idx < states) {
            val p    = (idx >> mantBits) & 1
            val mInt = idx & ((1 << mantBits) - 1)
            val x    = (1.0 + mInt.toDouble / (1 << mantBits)) * (if (p == 1) 2.0 else 1.0)
            val y    = Math.sqrt(x)
            var mOut = roundMant(y - 1.0, mantBits)
            var eAdj = 0
            if (mOut >= (1 << mantBits)) { mOut = 0; eAdj = 1 }
            B((eAdj << mantBits) | mOut, romEntryBits bits)
          } else B(0, romEntryBits bits)
        }
      case SfuFunc.Log =>
        val states = 1 << mantBits
        for (idx <- 0 until pageSize) yield {
          if (idx < states) {
            val frac = Math.log(1.0 + idx.toDouble / states) / Math.log(2.0)
            B(roundMant(frac, 8), romEntryBits bits)
          } else B(0, romEntryBits bits)
        }
      case _ => Seq.fill(pageSize)(B(0, romEntryBits bits))
    }

    val mantRoms  = Seq.fill(lanes)(Mem(Bits(romEntryBits bits), initialContent = algRomContent))
    val stepReady = Bool()
    val outValid  = RegInit(False)
    stepReady    := io.out.ready || !outValid
    io.in.ready  := stepReady
    when(stepReady) {
      outValid := io.in.valid
    }

    val log2e      = S(94548, 18 bits)
    val log2ToBase = (if (cfg.rounding == RoundingMode.Rne) MathLUTs.roundRNE(Math.log(2.0) / Math.log(cfg.logBase) * 65536.0)
                      else Math.round(Math.log(2.0) / Math.log(cfg.logBase) * 65536.0)).toInt
    val biasSInt   = S(bias, expBits + 2 bits)
    val (satExp, satMant) = spinalML.utils.Float.satEncoding(expBits, mantBits)

    // Pre-decode requested algebraic function metadata from io.funcId
    val algPageId = if (algFuncs.length == 1) null else UInt(algPageIdxW bits)
    if (algFuncs.length > 1) {
      algPageId := U(0, algPageIdxW bits)
      for (f <- algFuncs) {
        when(io.funcId === cfg.funcIndex(f)) {
          algPageId := algFuncIndex(f)
        }
      }
    }
    val regFuncId = RegNextWhen(io.funcId, stepReady, init = U(0, cfg.funcIdW bits))
    val outPayload = Vec(dataType, lanes)

    for (l <- 0 until lanes) {
      val x       = io.in.payload(l).asInstanceOf[FloatML]
      val isZero  = x.exponent === 0
      val expDiff = x.exponent.intoSInt.resize(expBits + 2) - biasSInt

      // Exp precompute
      val expShiftS  = expDiff - mantBits + 8
      val expIsLeft  = expShiftS > 0
      val expShiftA  = Mux(expIsLeft, expShiftS, -expShiftS).asUInt
      val mantWith1  = (B"1" ## x.mantissa).asUInt
      val absFixed   = Mux(expIsLeft,
        Mux(expShiftA > 15, U(0xFFFF, 16 bits), (mantWith1 << expShiftA.resize(4)).resize(16)),
        Mux(expShiftA > 15, U(0, 16 bits), (mantWith1 >> expShiftA.resize(4)).resize(16)))
      val fixedX     = Mux(x.sign, -absFixed.intoSInt, absFixed.intoSInt)
      val yExpFixed  = fixedX * log2e
      val expIntI    = (yExpFixed >> 24).resize(expBits + 2 bits)
      val expIdxF    = yExpFixed(23 downto (24 - expLutBits)).asUInt

      // Select ROM sub-index for the active function
      val subIdx = UInt(maxIdxBits bits)
      subIdx := x.mantissa.resize(maxIdxBits)
      if (cfg.has(SfuFunc.Exp)) {
        when(io.funcId === cfg.funcIndex(SfuFunc.Exp)) {
          subIdx := expIdxF.resize(maxIdxBits)
        }
      }
      if (cfg.has(SfuFunc.Rsqrt) || cfg.has(SfuFunc.Sqrt)) {
        val parity = expDiff.lsb.asUInt
        val parIdx = (parity @@ x.mantissa).resize(maxIdxBits)
        if (cfg.has(SfuFunc.Rsqrt)) when(io.funcId === cfg.funcIndex(SfuFunc.Rsqrt)) { subIdx := parIdx }
        if (cfg.has(SfuFunc.Sqrt))  when(io.funcId === cfg.funcIndex(SfuFunc.Sqrt))  { subIdx := parIdx }
      }

      val romAddr = if (algFuncs.length == 1) subIdx.resize(romAddrW) else (algPageId ## subIdx).asUInt.resize(romAddrW)
      val rdBits  = mantRoms(l).readSync(romAddr, enable = stepReady)

      // Delay stage-0 metadata in sync with readSync
      val regIsZero    = RegNextWhen(isZero, stepReady, init = False)
      val regSign      = RegNextWhen(x.sign, stepReady, init = False)
      val regExpDiff   = RegNextWhen(expDiff, stepReady, init = S(0, expBits + 2 bits))
      val regMantIs0   = RegNextWhen(x.mantissa === 0, stepReady, init = False)
      val regExpIntI   = RegNextWhen(expIntI, stepReady, init = S(0, expBits + 2 bits))

      val res = FloatML(expBits, mantBits)
      res.sign     := False
      res.exponent := 0
      res.mantissa := 0

      if (cfg.has(SfuFunc.Exp)) {
        when(regFuncId === cfg.funcIndex(SfuFunc.Exp)) {
          val newExp = regExpIntI + biasSInt
          when(regIsZero) {
            res.exponent := bias
            res.mantissa := 0
          } elsewhen(newExp <= 0) {
            res.exponent := 0
            res.mantissa := 0
          } elsewhen(newExp >= ((1 << expBits) - 1)) {
            res.exponent := (1 << expBits) - 1
            res.mantissa := 0
          } otherwise {
            res.exponent := newExp.asUInt.resize(expBits)
            res.mantissa := rdBits(mantBits - 1 downto 0).asUInt
          }
        }
      }

      if (cfg.has(SfuFunc.Reciprocal)) {
        when(regFuncId === cfg.funcIndex(SfuFunc.Reciprocal)) {
          val sh     = Mux(regMantIs0, S(0, expBits + 2 bits), S(1, expBits + 2 bits))
          val newExp = biasSInt - regExpDiff - sh
          res.sign := regSign
          when(regIsZero) {
            res.exponent := (1 << expBits) - 1
            res.mantissa := 0
          } elsewhen(newExp <= 0) {
            res.exponent := 0
            res.mantissa := 0
          } elsewhen(newExp >= ((1 << expBits) - 1)) {
            res.exponent := satExp
            res.mantissa := satMant
          } otherwise {
            res.exponent := newExp.asUInt.resize(expBits)
            res.mantissa := rdBits(mantBits - 1 downto 0).asUInt
          }
        }
      }

      if (cfg.has(SfuFunc.Rsqrt)) {
        when(regFuncId === cfg.funcIndex(SfuFunc.Rsqrt)) {
          val eAdj   = Mux(rdBits(mantBits), S(-1, expBits + 2 bits), S(0, expBits + 2 bits))
          val newExp = -(regExpDiff >> 1) + eAdj + biasSInt
          when(regSign) {
            res.exponent := 0
            res.mantissa := 0
          } elsewhen(regIsZero || newExp >= ((1 << expBits) - 1)) {
            res.exponent := (1 << expBits) - 1
            res.mantissa := 0
          } elsewhen(newExp > 0) {
            res.exponent := newExp.asUInt.resize(expBits)
            res.mantissa := rdBits(mantBits - 1 downto 0).asUInt
          }
        }
      }

      if (cfg.has(SfuFunc.Sqrt)) {
        when(regFuncId === cfg.funcIndex(SfuFunc.Sqrt)) {
          val eAdj   = Mux(rdBits(mantBits), S(1, expBits + 2 bits), S(0, expBits + 2 bits))
          val newExp = (regExpDiff >> 1) + eAdj + biasSInt
          when(!regSign && !regIsZero && newExp > 0 && newExp < ((1 << expBits) - 1)) {
            res.exponent := newExp.asUInt.resize(expBits)
            res.mantissa := rdBits(mantBits - 1 downto 0).asUInt
          } elsewhen(!regSign && !regIsZero && newExp >= ((1 << expBits) - 1)) {
            res.exponent := (1 << expBits) - 1
            res.mantissa := 0
          }
        }
      }

      if (cfg.has(SfuFunc.Log)) {
        when(regFuncId === cfg.funcIndex(SfuFunc.Log)) {
          val fracBits  = rdBits(7 downto 0).asUInt
          val log2Fixed = (((regExpDiff << 8).asUInt) | fracBits.resize(regExpDiff.getWidth + 8)).asSInt
          val yFull     = (log2Fixed * S(log2ToBase, 18 bits)).resize(32 bits)
          val absV      = Mux(yFull < 0, -yFull, yFull)
          val lzdZero   = absV === 0
          val lz        = spinal.lib.OHToUInt(spinal.lib.OHMasking.first(absV.asBits.reversed))
          val realExp   = (S(31 - 24, 10 bits) - lz.intoSInt.resize(10)).resize(10)
          val finExp    = realExp + S(bias, 10 bits)
          val aligned   = (absV.asUInt << lz).resize(32)
          val mantVal   = aligned(30 downto 31 - mantBits)

          when(!regSign && !regIsZero && !lzdZero) {
            when(finExp >= ((1 << expBits) - 1)) {
              res.sign     := yFull.msb
              res.exponent := ((1 << expBits) - 1)
              res.mantissa := 0
            } elsewhen(finExp > 0) {
              res.sign     := yFull.msb
              res.exponent := finExp.asUInt.resize(expBits)
              res.mantissa := mantVal
            }
          }
        }
      }

      outPayload(l).assignFrom(res.asInstanceOf[T])
    }

    io.out.valid   := outValid
    io.out.payload := outPayload

  } else {
    throw new IllegalArgumentException(
      s"SharedSfuUnit supports bitWidth <= 8 or FloatML > 8b (BF16/FP16); got ${bitWidth}-bit non-float")
  }
}
