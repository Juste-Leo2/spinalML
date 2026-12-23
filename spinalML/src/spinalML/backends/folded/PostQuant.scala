// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.dtypes.FloatML
import spinalML.utils.{Float => MlFloat}

/**
 * Runtime integer requantization and saturation math, bit-exact with
 * [[spinalML.ops.RequantizeMath.shiftSaturate]] for dynamic `shift`.
 */
object PostQuantMath {

  /** Pre-decoded shift controls and thermometer sticky mask derived solely from `shift`. */
  case class ShiftPredecode(
    overflowShift: Bool,
    shiftClamped: UInt,
    shiftMinus1: UInt,
    shiftNz: Bool,
    stickyMask: Bits
  )

  /**
   * Decode barrel-shift clamps and thermometer `stickyMask` (`bit b = shift > b + 1`)
   * without a wide left-shift + subtractor carry chain.
   */
  def decodeShift(
    inW: Int,
    shift: UInt,
    rounding: RoundingMode = RoundingConfig.current
  ): ShiftPredecode = {
    val idxW = log2Up(inW max 2)
    val cmpW = shift.getWidth max log2Up(inW + 1)
    val shiftExt = shift.resize(cmpW)
    val overflowShift = shiftExt >= U(inW, cmpW bits)
    val shiftClamped = Mux(overflowShift, U(inW - 1, idxW bits), shift.resize(idxW))

    if (rounding == RoundingMode.Truncate) {
      ShiftPredecode(overflowShift, shiftClamped, U(0, idxW bits), False, B(0, inW bits))
    } else {
      val shiftMinus1 = Mux(shift === 0, U(0, idxW bits), (shift - 1).resize(idxW))
      val shiftNz = shiftExt =/= U(0, cmpW bits)
      val stickyMask = Bits(inW bits)
      for (b <- 0 until inW) {
        // Bit b lies strictly below (shift - 1) iff shift >= 2 && b < shift - 1 (i.e. shift > b + 1)
        stickyMask(b) := (if (b + 1 >= (1 << cmpW)) False else (shiftExt > U(b + 1, cmpW bits)))
      }
      ShiftPredecode(overflowShift, shiftClamped, shiftMinus1, shiftNz, stickyMask)
    }
  }

  /**
   * Stage-A shift + RNE prep consuming pre-decoded shift controls and `stickyMask`
   * (allows registering [[decodeShift]] alongside an earlier multiply stage).
   */
  def runtimeShiftPrepDecoded(
    value: SInt,
    overflowShift: Bool,
    shiftClamped: UInt,
    shiftMinus1: UInt,
    shiftNz: Bool,
    stickyMask: Bits,
    rounding: RoundingMode = RoundingConfig.current
  ): (SInt, Bool, Bool) = {
    val inW = value.getWidth
    val rawShifted = (value >> shiftClamped).resize(inW)
    val roundUp = if (rounding == RoundingMode.Truncate) {
      False
    } else {
      val guard = (value.asUInt >> shiftMinus1)(0)
      val sticky = (value.asUInt & stickyMask.asUInt) =/= 0
      shiftNz && guard && (sticky || rawShifted(0))
    }
    (rawShifted, roundUp, overflowShift)
  }

  /**
   * Stage-A precomputation for [[runtimeShiftRound]]: performs the variable barrel shift,
   * guard/sticky extraction, and `roundUp` decision without the final increment adder.
   */
  def runtimeShiftPrep(
    value: SInt,
    shift: UInt,
    rounding: RoundingMode = RoundingConfig.current
  ): (SInt, Bool, Bool) = {
    val pre = decodeShift(value.getWidth, shift, rounding)
    runtimeShiftPrepDecoded(
      value, pre.overflowShift, pre.shiftClamped, pre.shiftMinus1, pre.shiftNz, pre.stickyMask, rounding
    )
  }

  /** Stage-B completion for [[runtimeShiftRound]]: conditional +1 increment and overflow select. */
  def runtimeShiftFinish(
    rawShifted: SInt,
    roundUp: Bool,
    overflowShift: Bool,
    negSrc: Bool,
    outWidth: Int,
    rounding: RoundingMode = RoundingConfig.current
  ): SInt = {
    val inW = rawShifted.getWidth
    val result = SInt(inW bits)
    if (rounding == RoundingMode.Truncate) {
      result := Mux(overflowShift, Mux(negSrc, S(-1, inW bits), S(0, inW bits)), rawShifted)
    } else {
      val rneVal = (rawShifted + Mux(roundUp, S(1, inW bits), S(0, inW bits))).resize(inW)
      result := Mux(overflowShift, S(0, inW bits), rneVal)
    }
    result.resize(outWidth)
  }

  /**
   * Arithmetic right shift with RNE (guard + sticky, tie-to-even) or truncation,
   * preserving full dynamic range prior to optional ReLU / zero-point / clamping.
   */
  def runtimeShiftRound(
    value: SInt,
    shift: UInt,
    outWidth: Int,
    rounding: RoundingMode = RoundingConfig.current
  ): SInt = {
    val (rawShifted, roundUp, overflowShift) = runtimeShiftPrep(value, shift, rounding)
    runtimeShiftFinish(rawShifted, roundUp, overflowShift, value.msb, outWidth, rounding)
  }

  /** Clamp a signed intermediate value to the two's-complement or unsigned range of `fmt`, encoded in `containerBits`. */
  def clampToFmt(value: SInt, fmt: QuantFmt, containerBits: Int): Bits = {
    val w = value.getWidth
    val (minV, maxV, elemW, signed) = fmt match {
      case QuantFmt.I8  => (-128L, 127L, 8, true)
      case QuantFmt.U8  => (0L, 255L, 8, false)
      case QuantFmt.I4  => (-8L, 7L, 4, true)
      case QuantFmt.U4  => (0L, 15L, 4, false)
      case QuantFmt.I16 => (-32768L, 32767L, 16, true)
      case QuantFmt.I2  => (-2L, 1L, 2, true)
      case QuantFmt.I1  => (-1L, 1L, 1, true)
      case QuantFmt.FP8 => (-128L, 127L, 8, true)
    }
    val clamped = Mux(value > S(maxV, w bits), S(maxV, w bits),
      Mux(value < S(minV, w bits), S(minV, w bits), value))

    if (fmt == QuantFmt.I1) {
      val bitOut = Mux(clamped >= 0, B"1", B"0")
      bitOut.resize(containerBits)
    } else if (signed) {
      clamped.resize(elemW).asBits.resize(containerBits)
    } else {
      clamped.asUInt.resize(elemW).asBits.resize(containerBits)
    }
  }
}

case class PostQuantConfig(
  vecLanes: Int = 1,
  macK: Int = 4,
  accBits: Int = 32,
  outElemBits: Int = 8,
  multBits: Int = 18,
  maxShiftBits: Int = 6,
  enableBias: Boolean = true,
  enableRequant: Boolean = true,
  enableRelu: Boolean = true,
  enableZeroPointOut: Boolean = false,
  outFmts: Seq[QuantFmt] = Seq(QuantFmt.I8),
  rounding: RoundingMode = RoundingConfig.current
) {
  require(vecLanes >= 1 && macK >= 1 && macK % vecLanes == 0,
    s"PostQuantConfig requires vecLanes=$vecLanes to divide macK=$macK")
  require(outFmts.nonEmpty, "PostQuantConfig requires at least one output format")

  val intOutFmts: Seq[QuantFmt] = outFmts.filter(_ != QuantFmt.FP8).distinct
  val fmtIdW: Int               = log2Up((intOutFmts.length max 2))
  val prodBits: Int             = accBits + 1 + multBits

  def fmtIndex(fmt: QuantFmt): Int = {
    val idx = intOutFmts.indexOf(fmt)
    require(idx >= 0, s"Format $fmt not in PostQuantConfig.outFmts")
    idx
  }
}

case class PostQuantParams(cfg: PostQuantConfig) extends Bundle {
  val biasEn    = if (cfg.enableBias) Bool() else null
  val requantEn = if (cfg.enableRequant) Bool() else null
  val shift     = UInt(cfg.maxShiftBits bits)
  val reluEn    = if (cfg.enableRelu) Bool() else null
  val zpOut     = if (cfg.enableZeroPointOut) SInt(cfg.outElemBits + 2 bits) else null
  val outFmtId  = UInt(cfg.fmtIdW bits)
}

/**
 * Pipelined inline post-quantization unit (`acc -> +bias -> *scale -> >>shift+RNE -> ReLU -> +zp -> clamp`).
 *
 * Unused stages (`!enableBias`, `!enableRequant`, `!enableRelu`, single `outFmt`) are
 * pruned at elaboration time for minimum LUT/DSP overhead on GW2A-18.
 */
case class PostQuant(cfg: PostQuantConfig) extends Component {
  private val lanes = cfg.vecLanes

  val io = new Bundle {
    val params   = spinal.core.in(PostQuantParams(cfg))
    val bias     = if (cfg.enableBias) spinal.core.in(Vec(SInt(cfg.accBits bits), lanes)) else null
    val scaleMul = if (cfg.enableRequant) spinal.core.in(Vec(UInt(cfg.multBits bits), lanes)) else null
    val in       = slave(Stream(Vec(SInt(cfg.accBits bits), lanes)))
    val out      = master(Stream(Vec(Bits(cfg.outElemBits bits), lanes)))
  }

  case class Stage0Payload() extends Bundle {
    val biasSum  = Vec(SInt(cfg.accBits + 1 bits), lanes)
    val scaleMul = if (cfg.enableRequant) Vec(UInt(cfg.multBits bits), lanes) else null
    val params   = PostQuantParams(cfg)
  }

  case class Stage1Payload() extends Bundle {
    val scaled        = Vec(SInt(cfg.prodBits bits), lanes)
    val overflowShift = if (cfg.enableRequant) Bool() else null
    val shiftClamped  = if (cfg.enableRequant) UInt(log2Up(cfg.prodBits max 2) bits) else null
    val shiftMinus1   = if (cfg.enableRequant && cfg.rounding != RoundingMode.Truncate) UInt(log2Up(cfg.prodBits max 2) bits) else null
    val shiftNz       = if (cfg.enableRequant && cfg.rounding != RoundingMode.Truncate) Bool() else null
    val stickyMask    = if (cfg.enableRequant && cfg.rounding != RoundingMode.Truncate) Bits(cfg.prodBits bits) else null
    val params        = PostQuantParams(cfg)
  }

  // Stage 0: + bias (captures per-beat params, bias, and scaleMul atomically on io.in.fire)
  val s0Comb = Stream(Stage0Payload())
  s0Comb.arbitrationFrom(io.in)
  s0Comb.params := io.params
  for (l <- 0 until lanes) {
    val accExt = io.in.payload(l).resize(cfg.accBits + 1)
    if (cfg.enableBias) {
      val bExt = io.bias(l).resize(cfg.accBits + 1)
      s0Comb.biasSum(l) := Mux(io.params.biasEn, accExt + bExt, accExt)
    } else {
      s0Comb.biasSum(l) := accExt
    }
    if (cfg.enableRequant) {
      s0Comb.scaleMul(l) := io.scaleMul(l)
    }
  }
  val s0Reg = s0Comb.m2sPipe()

  // Stage 1: * scaleMul (positive Q multiplier -> signed product) + parallel shift pre-decode
  val s1Comb = Stream(Stage1Payload())
  s1Comb.arbitrationFrom(s0Reg)
  s1Comb.params := s0Reg.params
  if (cfg.enableRequant) {
    val effShift = Mux(s0Reg.params.requantEn, s0Reg.params.shift, U(0, cfg.maxShiftBits bits))
    val pre = PostQuantMath.decodeShift(cfg.prodBits, effShift, cfg.rounding)
    s1Comb.overflowShift := pre.overflowShift
    s1Comb.shiftClamped  := pre.shiftClamped
    if (cfg.rounding != RoundingMode.Truncate) {
      s1Comb.shiftMinus1 := pre.shiftMinus1
      s1Comb.shiftNz     := pre.shiftNz
      s1Comb.stickyMask  := pre.stickyMask
    }
  }
  for (l <- 0 until lanes) {
    if (cfg.enableRequant) {
      val scaleSigned = (B"0" ## s0Reg.scaleMul(l)).asSInt // non-negative multBits+1 signed
      val prod = (s0Reg.biasSum(l) * scaleSigned).resize(cfg.prodBits)
      s1Comb.scaled(l) := Mux(s0Reg.params.requantEn, prod, s0Reg.biasSum(l).resize(cfg.prodBits))
    } else {
      s1Comb.scaled(l) := s0Reg.biasSum(l).resize(cfg.prodBits)
    }
  }
  val s1Reg = s1Comb.m2sPipe()

  // Stage 2a: variable barrel-shift + guard/sticky/roundUp prep (using registered decodeShift)
  // Stage 2b: final RNE +1 increment -> optional ReLU -> optional +zpOut -> format clamp
  val clampInW = (cfg.outElemBits + 16) max 24

  val s2Out = if (cfg.enableRequant) {
    case class Stage2APayload() extends Bundle {
      val rawShifted    = Vec(SInt(cfg.prodBits bits), lanes)
      val roundUp       = Vec(Bool(), lanes)
      val overflowShift = Vec(Bool(), lanes)
      val negSrc        = Vec(Bool(), lanes)
      val params        = PostQuantParams(cfg)
    }

    val s2aComb = Stream(Stage2APayload())
    s2aComb.arbitrationFrom(s1Reg)
    s2aComb.params := s1Reg.params
    for (l <- 0 until lanes) {
      val (rawS, rUp, ovf) = PostQuantMath.runtimeShiftPrepDecoded(
        s1Reg.scaled(l),
        s1Reg.overflowShift,
        s1Reg.shiftClamped,
        if (cfg.rounding != RoundingMode.Truncate) s1Reg.shiftMinus1 else null,
        if (cfg.rounding != RoundingMode.Truncate) s1Reg.shiftNz else null,
        if (cfg.rounding != RoundingMode.Truncate) s1Reg.stickyMask else null,
        cfg.rounding
      )
      s2aComb.rawShifted(l)    := rawS
      s2aComb.roundUp(l)       := rUp
      s2aComb.overflowShift(l) := ovf
      s2aComb.negSrc(l)        := s1Reg.scaled(l).msb
    }
    val s2aReg = s2aComb.m2sPipe()

    val s2bComb = Stream(Vec(Bits(cfg.outElemBits bits), lanes))
    s2bComb.arbitrationFrom(s2aReg)
    for (l <- 0 until lanes) {
      val shifted = PostQuantMath.runtimeShiftFinish(
        s2aReg.rawShifted(l), s2aReg.roundUp(l), s2aReg.overflowShift(l), s2aReg.negSrc(l), clampInW, cfg.rounding
      )
      val postRelu = if (cfg.enableRelu) {
        Mux(s2aReg.params.reluEn && shifted < 0, S(0, clampInW bits), shifted)
      } else {
        shifted
      }
      val withZp = if (cfg.enableZeroPointOut) {
        (postRelu + s2aReg.params.zpOut.resize(clampInW)).resize(clampInW)
      } else {
        postRelu
      }
      val candidates = cfg.intOutFmts.map(fmt => PostQuantMath.clampToFmt(withZp, fmt, cfg.outElemBits))
      s2bComb.payload(l) := (if (candidates.size == 1) candidates.head else Vec(candidates)(s2aReg.params.outFmtId))
    }
    s2bComb
  } else {
    val s2Comb = Stream(Vec(Bits(cfg.outElemBits bits), lanes))
    s2Comb.arbitrationFrom(s1Reg)
    for (l <- 0 until lanes) {
      val shifted = s1Reg.scaled(l).resize(clampInW)
      val postRelu = if (cfg.enableRelu) {
        Mux(s1Reg.params.reluEn && shifted < 0, S(0, clampInW bits), shifted)
      } else {
        shifted
      }
      val withZp = if (cfg.enableZeroPointOut) {
        (postRelu + s1Reg.params.zpOut.resize(clampInW)).resize(clampInW)
      } else {
        postRelu
      }
      val candidates = cfg.intOutFmts.map(fmt => PostQuantMath.clampToFmt(withZp, fmt, cfg.outElemBits))
      s2Comb.payload(l) := (if (candidates.size == 1) candidates.head else Vec(candidates)(s1Reg.params.outFmtId))
    }
    s2Comb
  }

  // Register ready backpressure as well as valid/payload (`<-/<` = m2sPipe + s2mPipe)
  // so downstream FSM/packer ready logic does not chain backward to gemm.outFifo.
  io.out <-/< s2Out
}

/**
 * Floating-point post-quantization drain (`+ bias -> * scale -> optional ReLU`).
 */
case class PostQuantFloat(
  lanes: Int,
  expBits: Int,
  mantBits: Int,
  enableBias: Boolean = true,
  enableScale: Boolean = true,
  enableRelu: Boolean = true
) extends Component {

  val io = new Bundle {
    val biasEn  = if (enableBias) spinal.core.in(Bool()) else null
    val scaleEn = if (enableScale) spinal.core.in(Bool()) else null
    val reluEn  = if (enableRelu) spinal.core.in(Bool()) else null
    val bias    = if (enableBias) spinal.core.in(Vec(FloatML(expBits, mantBits), lanes)) else null
    val scale   = if (enableScale) spinal.core.in(Vec(FloatML(expBits, mantBits), lanes)) else null
    val in      = slave(Stream(Vec(FloatML(expBits, mantBits), lanes)))
    val out     = master(Stream(Vec(FloatML(expBits, mantBits), lanes)))
  }

  case class StagePayload() extends Bundle {
    val data    = Vec(FloatML(expBits, mantBits), lanes)
    val scale   = if (enableScale) Vec(FloatML(expBits, mantBits), lanes) else null
    val scaleEn = if (enableScale) Bool() else null
    val reluEn  = if (enableRelu) Bool() else null
  }

  val s0Comb = Stream(StagePayload())
  s0Comb.arbitrationFrom(io.in)
  for (l <- 0 until lanes) {
    s0Comb.data(l) := (if (enableBias) {
      Mux(io.biasEn, MlFloat.add(io.in.payload(l), io.bias(l)), io.in.payload(l))
    } else {
      io.in.payload(l)
    })
    if (enableScale) s0Comb.scale(l) := io.scale(l)
  }
  if (enableScale) s0Comb.scaleEn := io.scaleEn
  if (enableRelu) s0Comb.reluEn := io.reluEn

  val s0Reg = s0Comb.m2sPipe()

  val s1Comb = Stream(Vec(FloatML(expBits, mantBits), lanes))
  s1Comb.arbitrationFrom(s0Reg)
  for (l <- 0 until lanes) {
    val scaled = if (enableScale) {
      Mux(s0Reg.scaleEn, MlFloat.mul(s0Reg.data(l), s0Reg.scale(l)), s0Reg.data(l))
    } else {
      s0Reg.data(l)
    }
    val afterRelu = if (enableRelu) {
      Mux(s0Reg.reluEn && scaled.sign && (scaled.exponent =/= 0), MlFloat.zero(expBits, mantBits), scaled)
    } else {
      scaled
    }
    s1Comb.payload(l) := afterRelu
  }

  io.out <-/< s1Comb
}

/** Word output from [[PostQuantWordPacker]], ready to write directly to `SRAM_A`. */
case class PostQuantWord(macK: Int, elemBits: Int) extends Bundle {
  val data       = Vec(Bits(elemBits bits), macK)
  val isRowLast  = Bool()
}

/**
 * Packs `vecLanes`-wide quantized beats into `macK`-element `SRAM_A` words (`vecLanes | macK`),
 * tracking per-row column progress (`curCols`) and flushing zero-padded end-of-row partial words.
 *
 * Completely eliminates generic runtime `RepackOp` arbiters.
 */
case class PostQuantWordPacker(
  macK: Int,
  vecLanes: Int,
  elemBits: Int,
  maxCols: Int = 4096
) extends Component {
  require(macK >= 1 && vecLanes >= 1 && macK % vecLanes == 0,
    s"PostQuantWordPacker requires vecLanes=$vecLanes to divide macK=$macK")

  val io = new Bundle {
    val curCols = spinal.core.in(UInt(log2Up(maxCols + 1) bits))
    val in      = slave(Stream(Vec(Bits(elemBits bits), vecLanes)))
    val wordOut = master(Stream(PostQuantWord(macK, elemBits)))
  }

  private val colW    = log2Up(maxCols + 1)
  private val subIdxW = log2Up(macK max 2)

  val colCnt    = Reg(UInt(colW bits)) init (0)
  val subIdx    = Reg(UInt(subIdxW bits)) init (0)
  val wordBuf   = Vec(Reg(Bits(elemBits bits)) init (0), macK)
  val wordValid = RegInit(False)
  val wordLast  = RegInit(False)

  io.in.ready            := !wordValid || io.wordOut.ready
  io.wordOut.valid       := wordValid
  io.wordOut.payload.data := wordBuf
  io.wordOut.payload.isRowLast := wordLast

  // Consume drained word first; if io.in also fires below, it overwrites cleanly.
  when(io.wordOut.fire) {
    wordValid := False
    wordLast  := False
    for (k <- 0 until macK) {
      wordBuf(k) := 0
    }
  }

  when(io.in.fire) {
    val remCols   = (io.curCols - colCnt).resize(colW)
    val nextCol   = (colCnt +^ U(vecLanes)).resize(colW + 1)
    val rowEnded  = nextCol >= io.curCols.resize(colW + 1)
    val nextSub   = (subIdx +^ U(vecLanes)).resize(log2Up(macK + 1))
    val wordFull  = nextSub >= U(macK)
    val doFlush   = rowEnded || wordFull

    // Compute exact post-write buffer contents so tail lanes past curCols are strictly 0.
    val nextWord = Vec(Bits(elemBits bits), macK)
    for (k <- 0 until macK) {
      nextWord(k) := Mux(io.wordOut.fire, B(0, elemBits bits), wordBuf(k))
    }
    for (l <- 0 until vecLanes) {
      when(U(l, colW bits) < remCols) {
        val dst = (subIdx +^ U(l)).resize(subIdxW)
        nextWord(dst) := io.in.payload(l)
      }
    }
    wordBuf := nextWord

    when(doFlush) {
      wordValid := True
      wordLast  := rowEnded
      subIdx    := 0
    } otherwise {
      subIdx    := nextSub.resize(subIdxW)
    }

    colCnt := Mux(rowEnded, U(0, colW bits), nextCol.resize(colW))
  }
}
