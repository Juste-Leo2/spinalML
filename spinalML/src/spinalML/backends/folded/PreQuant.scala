// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinalML.dtypes.FloatML

/**
 * Supported activation/weight storage encodings decoded by [[PreQuantVector]]
 * and [[PreQuantBitStreamUnpacker]].
 */
sealed trait QuantFmt
object QuantFmt {
  case object I8  extends QuantFmt
  case object U8  extends QuantFmt
  case object I4  extends QuantFmt
  case object U4  extends QuantFmt
  case object I2  extends QuantFmt
  case object I1  extends QuantFmt // BitNet / BNN: 0 -> -1, 1 -> +1
  case object I16 extends QuantFmt
  case object FP8 extends QuantFmt // E4M3

  def elemBits(fmt: QuantFmt): Int = fmt match {
    case I1  => 1
    case I2  => 2
    case I4  => 4
    case U4  => 4
    case I8  => 8
    case U8  => 8
    case FP8 => 8
    case I16 => 16
  }
}

/**
 * Elaboration-time profile for [[PreQuantVector]] / [[PreQuantBitStreamUnpacker]].
 *
 * Unused formats are omitted from the generated mux tree (single-format models
 * pay zero decoding LUTs).
 */
case class PreQuantProfile(
  supportedFmts: Seq[QuantFmt] = Seq(QuantFmt.I8),
  internalBits: Int = 9,
  enableZeroPoint: Boolean = false,
  pipelineStage: Boolean = true
) {
  require(supportedFmts.nonEmpty, "PreQuantProfile requires at least one supported format")
  val intFmts: Seq[QuantFmt] = supportedFmts.filter(_ != QuantFmt.FP8).distinct
  require(intFmts.nonEmpty || supportedFmts.contains(QuantFmt.FP8),
    "PreQuantProfile requires valid formats")

  val maxElemBits: Int = if (intFmts.nonEmpty) intFmts.map(QuantFmt.elemBits).max else 8
  val minElemBits: Int = if (intFmts.nonEmpty) intFmts.map(QuantFmt.elemBits).min else 8
  require(internalBits >= (if (intFmts.contains(QuantFmt.U8) || enableZeroPoint) 9 else maxElemBits),
    s"PreQuantProfile: internalBits=$internalBits too small for ${intFmts.mkString(",")} (zp=$enableZeroPoint)")

  val containerBits: Int = if (intFmts.contains(QuantFmt.I16)) 16 else 8
  val maxPackFactor: Int = containerBits / minElemBits
  val fmtIdW: Int        = log2Up((intFmts.length max 2))
  val subIdxW: Int       = log2Up((maxPackFactor max 2))

  def fmtIndex(fmt: QuantFmt): Int = {
    val idx = intFmts.indexOf(fmt)
    require(idx >= 0, s"Format $fmt is not in supported integer formats ${intFmts.mkString(",")}")
    idx
  }
}

/** Runtime configuration bundled alongside input streams to [[PreQuantVector]] / unpackers. */
case class PreQuantCtrl(profile: PreQuantProfile) extends Bundle {
  val fmtId     = UInt(profile.fmtIdW bits)
  val subIdx    = UInt(profile.subIdxW bits)
  val zeroPoint = if (profile.enableZeroPoint) SInt(profile.internalBits bits) else null
}

/** Combinational element decoders shared by stream adapters and SRAM bridges. */
object PreQuantMath {

  /** Decode one sub-element inside an 8/16-bit container word into `SInt(profile.internalBits)`. */
  def decodeInt(
    raw: Bits,
    fmtId: UInt,
    subIdx: UInt,
    zeroPointOpt: Option[SInt],
    profile: PreQuantProfile
  ): SInt = {
    val outW = profile.internalBits
    val candidates = profile.intFmts.map { fmt =>
      val base: SInt = fmt match {
        case QuantFmt.I8 =>
          raw(7 downto 0).asSInt.resize(outW)
        case QuantFmt.U8 =>
          (B"0" ## raw(7 downto 0)).asSInt.resize(outW)
        case QuantFmt.I16 =>
          raw(15 downto 0).asSInt.resize(outW)
        case QuantFmt.I4 =>
          val nib = Mux(subIdx(0), raw(7 downto 4), raw(3 downto 0))
          nib.asSInt.resize(outW)
        case QuantFmt.U4 =>
          val nib = Mux(subIdx(0), raw(7 downto 4), raw(3 downto 0))
          (B"0" ## nib).asSInt.resize(outW)
        case QuantFmt.I2 =>
          val crumb = subIdx(1 downto 0).mux(
            0 -> raw(1 downto 0),
            1 -> raw(3 downto 2),
            2 -> raw(5 downto 4),
            3 -> raw(7 downto 6)
          )
          crumb.asSInt.resize(outW)
        case QuantFmt.I1 =>
          val bitVal = raw(subIdx(2 downto 0))
          Mux(bitVal, S(1, outW bits), S(-1, outW bits))
        case QuantFmt.FP8 =>
          S(0, outW bits)
      }
      base
    }

    val decoded = if (candidates.size == 1) {
      candidates.head
    } else {
      val sel = Vec(candidates)
      sel(fmtId)
    }

    zeroPointOpt match {
      case Some(zp) => (decoded - zp).resize(outW)
      case None     => decoded
    }
  }

  /** Unpack an 8-bit FP8_E4M3 word into [[FloatML]]. */
  def decodeFp8E4M3(raw: Bits): FloatML = {
    val f = FloatML(4, 3)
    f.sign := raw(7)
    f.exponent := raw(6 downto 3).asUInt
    f.mantissa := raw(2 downto 0).asUInt
    f
  }
}

/**
 * Vectorized `PreQuant` lane decoder (`Vec[Bits] -> Vec[SInt(internalBits)]`).
 *
 * Optionally registers the output stream (`pipelineStage = true`) to guarantee
 * a clean timing boundary before [[GemmEngine]] MACs or SRAM writes.
 */
case class PreQuantVector(profile: PreQuantProfile, lanes: Int) extends Component {
  require(lanes >= 1)

  val io = new Bundle {
    val ctrl = spinal.core.in(PreQuantCtrl(profile))
    val in   = slave(Stream(Vec(Bits(profile.containerBits bits), lanes)))
    val out  = master(Stream(Vec(SInt(profile.internalBits bits), lanes)))
  }

  val decodedVec = Vec(SInt(profile.internalBits bits), lanes)
  val zpOpt      = if (profile.enableZeroPoint) Some(io.ctrl.zeroPoint) else None
  for (l <- 0 until lanes) {
    decodedVec(l) := PreQuantMath.decodeInt(io.in.payload(l), io.ctrl.fmtId, io.ctrl.subIdx, zpOpt, profile)
  }

  val preStage = Stream(Vec(SInt(profile.internalBits bits), lanes))
  preStage.arbitrationFrom(io.in)
  preStage.payload := decodedVec

  if (profile.pipelineStage) {
    io.out <-< preStage
  } else {
    io.out << preStage
  }
}

/**
 * Multi-beat sub-byte word unpacker (`1` packed `macK * containerBits` word -> `1..8` `macK`-element chunks).
 *
 * Example: with `macK = 4`, one 32-bit word (`4 * 8` bits) yields:
 * - `I8/U8`: `1` chunk of `4` elements
 * - `I4/U4`: `2` chunks of `4` nibbles (low nibbles then high nibbles)
 * - `I2`:    `4` chunks of `4` 2-bit elements
 * - `I1`:    `8` chunks of `4` binary weights (`+1` / `-1`)
 */
case class PreQuantBitStreamUnpacker(profile: PreQuantProfile, macK: Int) extends Component {
  require(macK >= 1)
  require(profile.containerBits == 8,
    "PreQuantBitStreamUnpacker currently expects byte-sized container lanes (up to 8b)")

  val io = new Bundle {
    val fmtId     = spinal.core.in(UInt(profile.fmtIdW bits))
    val zeroPoint = if (profile.enableZeroPoint) spinal.core.in(SInt(profile.internalBits bits)) else null
    val in        = slave(Stream(Bits(macK * 8 bits)))
    val out       = master(Stream(Vec(SInt(profile.internalBits bits), macK)))
  }

  val packStepsMinus1 = UInt(profile.subIdxW bits)
  if (profile.intFmts.size == 1) {
    packStepsMinus1 := U(profile.containerBits / QuantFmt.elemBits(profile.intFmts.head) - 1, profile.subIdxW bits)
  } else {
    val stepTable = Vec(profile.intFmts.map(f => U(profile.containerBits / QuantFmt.elemBits(f) - 1, profile.subIdxW bits)))
    packStepsMinus1 := stepTable(io.fmtId)
  }

  val subCnt = Reg(UInt(profile.subIdxW bits)) init (0)
  val zpOpt  = if (profile.enableZeroPoint) Some(io.zeroPoint) else None

  val stage = Stream(Vec(SInt(profile.internalBits bits), macK))
  stage.valid := io.in.valid
  for (k <- 0 until macK) {
    val byteSlice = io.in.payload((k + 1) * 8 - 1 downto k * 8)
    stage.payload(k) := PreQuantMath.decodeInt(byteSlice, io.fmtId, subCnt, zpOpt, profile)
  }

  val isLastSub = subCnt === packStepsMinus1
  io.in.ready := stage.ready && isLastSub

  when(stage.fire) {
    when(isLastSub) {
      subCnt := 0
    } otherwise {
      subCnt := subCnt + 1
    }
  }

  if (profile.pipelineStage) {
    io.out <-< stage
  } else {
    io.out << stage
  }
}

/** Converts byte-packed FP8 E4M3 lanes into [[FloatML]](4, 3). */
case class PreQuantFp8Adapter(lanes: Int, pipelineStage: Boolean = true) extends Component {
  val io = new Bundle {
    val in  = slave(Stream(Vec(Bits(8 bits), lanes)))
    val out = master(Stream(Vec(FloatML(4, 3), lanes)))
  }

  val comb = Stream(Vec(FloatML(4, 3), lanes))
  comb.arbitrationFrom(io.in)
  for (l <- 0 until lanes) {
    comb.payload(l) := PreQuantMath.decodeFp8E4M3(io.in.payload(l))
  }

  if (pipelineStage) io.out <-< comb else io.out << comb
}
