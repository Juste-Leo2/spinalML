// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.dsp.{DspConfig, DspMul}
import spinalML.dtypes.FloatML
import spinalML.ops.IntDiv
import spinalML.utils.{Float => MlFloat}

/** Element-wise vector operations unified in [[VectorAluUnit]]. */
sealed trait VecAluOp
object VecAluOp {
  case object Add       extends VecAluOp
  case object Sub       extends VecAluOp
  case object Mul       extends VecAluOp
  case object ScaleAdd  extends VecAluOp // a * x + b
  case object Relu      extends VecAluOp
  case object LeakyRelu extends VecAluOp
  case object Abs       extends VecAluOp
  case object Div       extends VecAluOp
}

case class VectorAluConfig(
  vecLanes: Int = 1,
  enabledOps: Seq[VecAluOp] = Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd, VecAluOp.Relu),
  maxShiftBits: Int = 5,
  dspConfig: DspConfig = DspConfig.default
) {
  require(vecLanes >= 1)
  require(enabledOps.nonEmpty)

  val ops: Seq[VecAluOp] = enabledOps.distinct
  val opIdW: Int         = log2Up(ops.length max 2)

  def opIndex(op: VecAluOp): Int = {
    val idx = ops.indexOf(op)
    require(idx >= 0, s"ALU op $op is not enabled in VectorAluConfig")
    idx
  }

  def has(op: VecAluOp): Boolean = ops.contains(op)
}

/** Input beat for [[VectorAluUnit]] (`x` primary vector, `a`/`b` auxiliary operands or parameters). */
case class VecAluBeat[T <: Data](dataType: HardType[T], cfg: VectorAluConfig) extends Bundle {
  val opId  = UInt(cfg.opIdW bits)
  val x     = Vec(dataType, cfg.vecLanes)
  val a     = Vec(dataType, cfg.vecLanes) // Scale factor (`ScaleAdd`) or LHS (`Add`/`Sub`/`Mul`/`Div` -> uses x and a)
  val b     = Vec(dataType, cfg.vecLanes) // Offset (`ScaleAdd`: a * x + b)
  val shift = UInt(cfg.maxShiftBits bits)
}

/**
 * Unified, elaboration-pruned vector ALU (`vecLanes` wide, 1-cycle registered stage).
 *
 * Operand convention per op:
 * - `Add`      : `x + a`
 * - `Sub`      : `x - a` (saturating for SInt/UInt matching `Softmax1D` / `SubOp`, IEEE for `FloatML`)
 * - `Mul`      : `x * a`
 * - `ScaleAdd` : `a * x + b`
 * - `Relu`     : `max(0, x)`
 * - `LeakyRelu`: `x < 0 ? (x >> shift) : x`
 * - `Abs`      : `|x|`
 * - `Div`      : `x / a` (`IntDiv` for SInt/UInt <= 8b)
 */
case class VectorAluUnit[T <: Data](
  dataType: HardType[T],
  cfg: VectorAluConfig
) extends Component {

  private val lanes   = cfg.vecLanes
  private val bitW    = dataType.getBitsWidth
  private val isFloat = dataType().isInstanceOf[FloatML]

  val io = new Bundle {
    val in  = slave(Stream(VecAluBeat(dataType, cfg)))
    val out = master(Stream(Vec(dataType, lanes)))
  }

  private def addElem(lhs: T, rhs: T): T = (lhs, rhs) match {
    case (vx: SInt, va: SInt)       => (vx + va).resize(bitW).asInstanceOf[T]
    case (vx: UInt, va: UInt)       => (vx + va).resize(bitW).asInstanceOf[T]
    case (vx: FloatML, va: FloatML) => MlFloat.add(vx, va).asInstanceOf[T]
    case _                          => throw new IllegalArgumentException("VectorAluUnit: unsupported dtype")
  }

  private def subElem(lhs: T, rhs: T): T = (lhs, rhs) match {
    case (vx: SInt, va: SInt) => (vx - va).resize(bitW).asInstanceOf[T]
    case (vx: UInt, va: UInt) => (vx - va).resize(bitW).asInstanceOf[T]
    case (vx: FloatML, va: FloatML) =>
      val negR = FloatML(va.expBits, va.mantBits)
      negR.sign     := !va.sign
      negR.exponent := va.exponent
      negR.mantissa := va.mantissa
      MlFloat.add(vx, negR).asInstanceOf[T]
    case _ => throw new IllegalArgumentException("VectorAluUnit: unsupported dtype")
  }

  private def mulElem(lhs: T, rhs: T): T = (lhs, rhs) match {
    case (vx: SInt, va: SInt)       => (vx * va).resize(bitW).asInstanceOf[T]
    case (vx: UInt, va: UInt)       => (vx * va).resize(bitW).asInstanceOf[T]
    case (vx: FloatML, va: FloatML) => MlFloat.mul(vx, va).asInstanceOf[T]
    case _                          => throw new IllegalArgumentException("VectorAluUnit: unsupported dtype")
  }

  val needMul = cfg.has(VecAluOp.Mul) || cfg.has(VecAluOp.ScaleAdd)

  val combOut = Vec(dataType, lanes)
  for (l <- 0 until lanes) {
    val px    = io.in.payload.x(l)
    val pa    = io.in.payload.a(l)
    val pb    = io.in.payload.b(l)
    val shift = io.in.payload.shift

    // Share one multiplier per lane between Mul and ScaleAdd
    val prodSharedOpt: Option[T] = if (needMul) Some(mulElem(px, pa)) else None

    val opValues = cfg.ops.map {
      case VecAluOp.Add =>
        addElem(px, pa)
      case VecAluOp.Sub =>
        subElem(px, pa)
      case VecAluOp.Mul =>
        prodSharedOpt.get
      case VecAluOp.ScaleAdd =>
        addElem(prodSharedOpt.get, pb)
      case VecAluOp.Relu =>
        px match {
          case vx: SInt    => Mux(vx < 0, S(0, bitW bits), vx).asInstanceOf[T]
          case vx: UInt    => vx.asInstanceOf[T]
          case vx: FloatML => Mux(vx.sign && (vx.exponent =/= 0), MlFloat.zero(vx.expBits, vx.mantBits), vx).asInstanceOf[T]
          case _           => throw new IllegalArgumentException("Relu: unsupported dtype")
        }
      case VecAluOp.LeakyRelu =>
        px match {
          case vx: SInt => Mux(vx < 0, (vx >> shift).resize(bitW), vx).asInstanceOf[T]
          case vx: UInt => vx.asInstanceOf[T]
          case vx: FloatML =>
            val neg        = FloatML(vx.expBits, vx.mantBits)
            val shiftedExp = vx.exponent.intoSInt - shift.intoSInt.resized
            when(shiftedExp <= 0 || vx.exponent === 0) {
              neg.sign     := False
              neg.exponent := 0
              neg.mantissa := 0
            } otherwise {
              neg.sign     := True
              neg.exponent := shiftedExp.asUInt.resized
              neg.mantissa := vx.mantissa
            }
            Mux(vx.sign, neg, vx).asInstanceOf[T]
          case _ => throw new IllegalArgumentException("LeakyRelu: unsupported dtype")
        }
      case VecAluOp.Abs =>
        px match {
          case vx: SInt => Mux(vx < 0, (-vx).resize(bitW), vx).asInstanceOf[T]
          case vx: UInt => vx.asInstanceOf[T]
          case vx: FloatML =>
            val outF = FloatML(vx.expBits, vx.mantBits)
            outF.sign     := False
            outF.exponent := vx.exponent
            outF.mantissa := vx.mantissa
            outF.asInstanceOf[T]
          case _ => throw new IllegalArgumentException("Abs: unsupported dtype")
        }
      case VecAluOp.Div =>
        (px, pa) match {
          case (vx: SInt, va: SInt) => IntDiv.signed(vx, va).asInstanceOf[T]
          case (vx: UInt, va: UInt) => IntDiv.unsigned(vx, va).asInstanceOf[T]
          case _                    => throw new IllegalArgumentException("VectorAluUnit Div handles integer types (Float Div uses Sfu(Recip)+Mul)")
        }
    }

    combOut(l) := (if (opValues.size == 1) opValues.head else Vec(opValues)(io.in.payload.opId))
  }

  val stage = Stream(Vec(dataType, lanes))
  stage.arbitrationFrom(io.in)
  stage.payload := combOut
  io.out <-< stage
}

/** Reduction & window pooling modes unified in [[ReducePoolUnit]]. */
sealed trait ReduceOpKind
object ReduceOpKind {
  case object Max extends ReduceOpKind // MaxPool1D/2D, Softmax row max
  case object Sum extends ReduceOpKind // Sum, AvgPool1D/2D (with shift), Mean, CumSum
}

case class ReducePoolConfig(
  vecLanes: Int = 1,
  enabledKinds: Seq[ReduceOpKind] = Seq(ReduceOpKind.Max, ReduceOpKind.Sum),
  maxLogWindow: Int = 8,
  enableNonPow2Avg: Boolean = false,
  avgMulBits: Int = 1,
  maxAvgShift: Int = 8,
  rounding: RoundingMode = RoundingConfig.current
) {
  require(vecLanes >= 1 && isPow2(vecLanes), "ReducePoolConfig requires power-of-two vecLanes")
  require(enabledKinds.nonEmpty)

  val kinds: Seq[ReduceOpKind] = enabledKinds.distinct
  val kindIdW: Int             = log2Up(kinds.length max 2)
  val shiftW: Int              = log2Up((maxLogWindow max maxAvgShift) + 1)
  val avgMulW: Int             = if (enableNonPow2Avg) (avgMulBits max 1) else 1

  def kindIndex(k: ReduceOpKind): Int = {
    val idx = kinds.indexOf(k)
    require(idx >= 0, s"ReduceOpKind $k not enabled")
    idx
  }
}

case class ReduceBeat[T <: Data](dataType: HardType[T], cfg: ReducePoolConfig) extends Bundle {
  val kindId      = UInt(cfg.kindIdW bits)
  val data        = Vec(dataType, cfg.vecLanes)
  val validMask   = Bits(cfg.vecLanes bits) // active lanes on this beat (e.g. partial last beat of row)
  val isFirst     = Bool()                  // resets accumulator on this beat
  val isLast      = Bool()                  // emits reduced output
  val acrossLanes = Bool()                  // True: collapse all vecLanes into scalar (lane 0); False: per-lane pooling
  val avgShift    = UInt(cfg.shiftW bits)   // if avgMul == 0 and > 0, divides final Sum by 2^avgShift; else reciprocal shift
  val avgMul      = UInt(cfg.avgMulW bits)  // 0 for pow2 shift fast path; else reciprocal multiplier (int) or 1/N bits (FloatML)
}

/**
 * Unified reduction / window pooling engine (`vecLanes` wide).
 *
 * Supports:
 * - Per-lane window accumulation (`acrossLanes = False`): `MaxPool1D/2D` and `AvgPool1D/2D`
 *   (bit-exact with `RequantizeMath` shift+RNE for integers and `exp - shift` for `FloatML`).
 * - Across-lane scalar reduction (`acrossLanes = True`): row `Max` and `Sum` / `Mean` for
 *   `Softmax1D` and `LayerNorm1D`.
 */
case class ReducePoolUnit[T <: Data](
  dataType: HardType[T],
  cfg: ReducePoolConfig
) extends Component {

  private val lanes   = cfg.vecLanes
  private val bitW    = dataType.getBitsWidth
  private val isFloat = dataType().isInstanceOf[FloatML]
  private val isSInt  = dataType().isInstanceOf[SInt]
  private val accW    = bitW + cfg.maxLogWindow + 2

  val io = new Bundle {
    val in  = slave(Stream(ReduceBeat(dataType, cfg)))
    val out = master(Stream(Vec(dataType, lanes)))
  }

  private def maxTwo(a: T, b: T): T = (a, b) match {
    case (va: SInt, vb: SInt)       => Mux(va > vb, va, vb).asInstanceOf[T]
    case (va: UInt, vb: UInt)       => Mux(va > vb, va, vb).asInstanceOf[T]
    case (va: FloatML, vb: FloatML) => MlFloat.max(va, vb).asInstanceOf[T]
    case _                          => throw new IllegalArgumentException("ReducePoolUnit: unsupported type")
  }

  private def minBoundVal: T = dataType() match {
    case s: SInt => S(-(1L << (bitW - 1)), bitW bits).asInstanceOf[T]
    case u: UInt => U(0, bitW bits).asInstanceOf[T]
    case f: FloatML =>
      val z = FloatML(f.expBits, f.mantBits)
      val (se, sm) = MlFloat.satEncoding(f.expBits, f.mantBits)
      z.sign     := True
      z.exponent := se
      z.mantissa := sm
      z.asInstanceOf[T]
    case _ => dataType().getZero
  }

  // Per-lane accumulators (max in `T`, sum widened in integer or FP32/FloatML)
  val accMax = Vec(Reg(dataType), lanes)
  accMax.foreach(r => r.init(minBoundVal))

  // For FloatML > 4 mantissa bits or narrow FloatML: accumulate sums in FP32 when FP,
  // or exact integer widened accumulator for SInt/UInt.
  private def accSumType: HardType[Data] = dataType() match {
    case _: SInt    => HardType(SInt(accW bits))
    case _: UInt    => HardType(UInt(accW bits))
    case f: FloatML =>
      if (f.mantBits > 4) HardType(FloatML(8, 23)) else HardType(FloatML(f.expBits, f.mantBits))
    case _ => throw new IllegalArgumentException("ReducePoolUnit: unsupported sum dtype")
  }

  private def toAccSum(v: T): Data = v match {
    case vs: SInt => vs.resize(accW)
    case vu: UInt => vu.resize(accW)
    case vf: FloatML =>
      if (vf.mantBits > 4) MlFloat.widen(vf, 8, 23) else vf
    case _ => v
  }

  private def zeroAccSum: Data = dataType() match {
    case _: SInt    => S(0, accW bits)
    case _: UInt    => U(0, accW bits)
    case f: FloatML => if (f.mantBits > 4) MlFloat.zero(8, 23) else MlFloat.zero(f.expBits, f.mantBits)
    case _          => accSumType().getZero
  }

  private def addAccSum(a: Data, b: Data): Data = (a, b) match {
    case (va: SInt, vb: SInt)       => (va + vb).resize(accW)
    case (va: UInt, vb: UInt)       => (va + vb).resize(accW)
    case (va: FloatML, vb: FloatML) => MlFloat.add(va, vb)
    case _                          => throw new IllegalArgumentException("ReducePoolUnit: sum mismatch")
  }

  private def finalizeAvg(sumVal: Data, shift: UInt, avgMul: UInt): T = sumVal match {
    case vs: SInt =>
      val minV = S(-(1L << (bitW - 1)), accW bits)
      val maxV = S((1L << (bitW - 1)) - 1, accW bits)
      val pow2Rnd = PostQuantMath.runtimeShiftRound(vs, shift, accW, cfg.rounding)
      val pow2Out = Mux(pow2Rnd > maxV, maxV, Mux(pow2Rnd < minV, minV, pow2Rnd)).resize(bitW)
      if (!cfg.enableNonPow2Avg) {
        pow2Out.asInstanceOf[T]
      } else {
        val prodW = accW + cfg.avgMulW + 1
        val nonPow2Out = if (cfg.rounding == RoundingMode.Truncate) {
          val mag = vs.abs.resize(accW)
          val qMag = ((mag * avgMul).resize(prodW) >> shift).resize(accW)
          val q = Mux(vs.msb, -qMag.intoSInt, qMag.intoSInt).resize(accW)
          Mux(q > maxV, maxV, Mux(q < minV, minV, q)).resize(bitW)
        } else {
          val mulS = (U(0, 1 bit) ## avgMul).asSInt
          val prod = (vs * mulS).resize(prodW)
          val rnd = PostQuantMath.runtimeShiftRound(prod, shift, prodW, cfg.rounding)
          val minP = S(-(1L << (bitW - 1)), prodW bits)
          val maxP = S((1L << (bitW - 1)) - 1, prodW bits)
          Mux(rnd > maxP, maxP, Mux(rnd < minP, minP, rnd)).resize(bitW)
        }
        Mux(avgMul === 0, pow2Out, nonPow2Out).asInstanceOf[T]
      }
    case vu: UInt =>
      val pow2Out = PostQuantMath.runtimeShiftRound(vu.asSInt.resize(accW + 1), shift, accW, cfg.rounding).asUInt.resize(bitW)
      if (!cfg.enableNonPow2Avg) {
        pow2Out.asInstanceOf[T]
      } else {
        val prodW = accW + cfg.avgMulW
        val prod = (vu * avgMul).resize(prodW)
        val nonPow2Out = PostQuantMath.runtimeShiftRound(prod.asSInt.resize(prodW + 1), shift, prodW, cfg.rounding).asUInt.resize(bitW)
        Mux(avgMul === 0, pow2Out, nonPow2Out).asInstanceOf[T]
      }
    case vf: FloatML =>
      val target = dataType().asInstanceOf[FloatML]
      val shExp  = vf.exponent.intoSInt - shift.intoSInt.resized
      val normPow2 = FloatML(vf.expBits, vf.mantBits)
      when(vf.exponent === 0 || shExp <= 0) {
        normPow2.sign     := False
        normPow2.exponent := 0
        normPow2.mantissa := 0
      } otherwise {
        normPow2.sign     := vf.sign
        normPow2.exponent := shExp.asUInt.resized
        normPow2.mantissa := vf.mantissa
      }
      val normF = if (!cfg.enableNonPow2Avg) {
        normPow2
      } else {
        val invF = FloatML(vf.expBits, vf.mantBits)
        invF.assignFromBits(avgMul.asBits.resize(vf.getBitsWidth))
        val mulF = MlFloat.mul(vf, invF)
        Mux(avgMul === 0, normPow2, mulF)
      }
      val outF = if (vf.expBits == target.expBits && vf.mantBits == target.mantBits) normF
                 else MlFloat.roundTo(normF, target.expBits, target.mantBits, cfg.rounding)
      outF.asInstanceOf[T]
    case _ => throw new IllegalArgumentException("ReducePoolUnit: finalize mismatch")
  }

  val accSum = Vec(Reg(accSumType()), lanes)
  accSum.foreach(r => r.init(zeroAccSum))

  // Compute step outputs combinational for current beat
  val nextMaxPerLane = Vec(dataType, lanes)
  val nextSumPerLane = Vec(accSumType(), lanes)
  for (l <- 0 until lanes) {
    val active = io.in.payload.validMask(l)
    val inElem = io.in.payload.data(l)
    val prevM  = Mux(io.in.payload.isFirst, minBoundVal, accMax(l))
    nextMaxPerLane(l) := Mux(active, maxTwo(prevM, inElem), prevM)

    val prevS  = Mux(io.in.payload.isFirst, zeroAccSum, accSum(l))
    val addVal = toAccSum(inElem)
    nextSumPerLane(l) := Mux(active, addAccSum(prevS, addVal), prevS)
  }

  // Optional across-lane tree reduction when acrossLanes = True
  def treeMax(nodes: Seq[T]): T =
    if (nodes.length == 1) nodes.head else treeMax(nodes.grouped(2).map(g => if (g.length == 2) maxTwo(g(0), g(1)) else g(0)).toSeq)

  def treeSum(nodes: Seq[Data]): Data =
    if (nodes.length == 1) nodes.head else treeSum(nodes.grouped(2).map(g => if (g.length == 2) addAccSum(g(0), g(1)) else g(0)).toSeq)

  val outStage = Stream(Vec(dataType, lanes))
  outStage.valid := io.in.valid && io.in.payload.isLast
  io.in.ready    := !io.in.payload.isLast || outStage.ready

  when(io.in.fire) {
    accMax := nextMaxPerLane
    accSum := nextSumPerLane
  }

  val zeroT = dataType().getZero
  val isMax = if (!cfg.kinds.contains(ReduceOpKind.Max)) {
    False
  } else if (!cfg.kinds.contains(ReduceOpKind.Sum)) {
    True
  } else {
    io.in.payload.kindId === cfg.kindIndex(ReduceOpKind.Max)
  }

  val maxCollapsed = treeMax(nextMaxPerLane.toSeq)
  val sumCollapsed = treeSum(nextSumPerLane.toSeq)

  for (l <- 0 until lanes) {
    val maxRes = Mux(io.in.payload.acrossLanes, if (l == 0) maxCollapsed else zeroT, nextMaxPerLane(l))
    val sumSrc = if (l == 0) Mux(io.in.payload.acrossLanes, sumCollapsed, nextSumPerLane(0)) else Mux(io.in.payload.acrossLanes, zeroAccSum, nextSumPerLane(l))
    val sumRes = Mux(io.in.payload.acrossLanes && U(l) =/= 0, zeroT, finalizeAvg(sumSrc, io.in.payload.avgShift, io.in.payload.avgMul))

    if (cfg.kinds.size == 1) {
      outStage.payload(l) := (if (cfg.kinds.head == ReduceOpKind.Max) maxRes else sumRes)
    } else {
      outStage.payload(l) := Mux(isMax, maxRes, sumRes)
    }
  }

  io.out <-< outStage
}
