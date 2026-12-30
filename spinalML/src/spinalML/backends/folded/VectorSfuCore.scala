// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinal.lib.fsm._
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.dsp.DspConfig
import spinalML.dtypes.FloatML
import spinalML.utils.MathLUTs

/** Unified command modes executed by [[VectorSfuCore]]. */
sealed trait VectorCoreMode
object VectorCoreMode {
  case object Alu        extends VectorCoreMode // Direct element-wise stream via VectorAluUnit
  case object Sfu        extends VectorCoreMode // Direct non-linear LUT/Alg+LUT via SharedSfuUnit
  case object ReducePool extends VectorCoreMode // Window/axis reduction & pooling via ReducePoolUnit
  case object Softmax    extends VectorCoreMode // 4-pass micro-sequence on rowMem + ALU + SFU + ReducePool
  case object LayerNorm  extends VectorCoreMode // 4-pass micro-sequence on rowMem + ALU + SFU + ReducePool
}

case class VectorSfuCoreConfig(
  vecLanes: Int = 2,
  maxRowElems: Int = 128,
  maxRows: Int = 64,
  maxLogWindow: Int = 8,
  enabledAluOps: Seq[VecAluOp] = Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd, VecAluOp.Relu, VecAluOp.LeakyRelu, VecAluOp.Abs),
  enabledSfuFuncs: Seq[SfuFunc] = Seq(SfuFunc.Exp, SfuFunc.Log, SfuFunc.Reciprocal, SfuFunc.Rsqrt, SfuFunc.Sqrt, SfuFunc.Sigmoid, SfuFunc.Tanh),
  enabledReduceKinds: Seq[ReduceOpKind] = Seq(ReduceOpKind.Max, ReduceOpKind.Sum),
  enableSoftmax: Boolean = true,
  enableLayerNorm: Boolean = true,
  enableNonPow2Avg: Boolean = false,
  avgMulBits: Int = 1,
  maxAvgShift: Int = 8,
  logBase: Double = Math.E,
  sigmoidInputScale: Double = 1.0,
  sigmoidInputZeroPoint: Int = 0,
  tanhInputScale: Double = 1.0,
  tanhInputZeroPoint: Int = 0,
  rounding: RoundingMode = RoundingConfig.current,
  dspConfig: DspConfig = DspConfig.default
) {
  require(vecLanes >= 1 && isPow2(vecLanes), "VectorSfuCoreConfig: vecLanes must be a power of 2")
  require(maxRowElems >= vecLanes && maxRowElems % vecLanes == 0)

  val maxRowBeats: Int = maxRowElems / vecLanes
  val rowElemsW: Int   = log2Up(maxRowElems + 1)
  val rowBeatsW: Int   = log2Up(maxRowBeats + 1)
  val rowAddrW: Int    = log2Up(maxRowBeats max 2)
  val rowsW: Int       = log2Up(maxRows + 1)
  val shiftW: Int      = log2Up((maxLogWindow max maxAvgShift) + 1) max 5

  val aluCfg: VectorAluConfig = {
    val reqAlu = scala.collection.mutable.ListBuffer[VecAluOp]()
    reqAlu ++= enabledAluOps
    if (enableSoftmax)   { reqAlu += VecAluOp.Sub; reqAlu += VecAluOp.Mul }
    if (enableLayerNorm) { reqAlu += VecAluOp.Add; reqAlu += VecAluOp.Sub; reqAlu += VecAluOp.Mul; reqAlu += VecAluOp.ScaleAdd }
    VectorAluConfig(vecLanes = vecLanes, enabledOps = reqAlu.toSeq.distinct, maxShiftBits = shiftW, dspConfig = dspConfig)
  }

  val sfuCfg: SharedSfuConfig = {
    val reqSfu = scala.collection.mutable.ListBuffer[SfuFunc]()
    reqSfu ++= enabledSfuFuncs
    if (enableSoftmax)   { reqSfu += SfuFunc.Exp; reqSfu += SfuFunc.Reciprocal }
    if (enableLayerNorm) { reqSfu += SfuFunc.Rsqrt }
    SharedSfuConfig(
      vecLanes = vecLanes,
      enabledFuncs = reqSfu.toSeq.distinct,
      logBase = logBase,
      sigmoidInputScale = sigmoidInputScale,
      sigmoidInputZeroPoint = sigmoidInputZeroPoint,
      tanhInputScale = tanhInputScale,
      tanhInputZeroPoint = tanhInputZeroPoint,
      rounding = rounding
    )
  }

  val reduceCfg: ReducePoolConfig = {
    val reqRed = scala.collection.mutable.ListBuffer[ReduceOpKind]()
    reqRed ++= enabledReduceKinds
    if (enableSoftmax)   { reqRed += ReduceOpKind.Max; reqRed += ReduceOpKind.Sum }
    if (enableLayerNorm) { reqRed += ReduceOpKind.Sum }
    ReducePoolConfig(
      vecLanes = vecLanes,
      enabledKinds = reqRed.toSeq.distinct,
      maxLogWindow = maxLogWindow,
      enableNonPow2Avg = enableNonPow2Avg,
      avgMulBits = avgMulBits,
      maxAvgShift = maxAvgShift,
      rounding = rounding
    )
  }
}

case class VectorSfuCmd(cfg: VectorSfuCoreConfig) extends Bundle {
  val mode        = UInt(3 bits) // 0:Alu, 1:Sfu, 2:ReducePool, 3:Softmax, 4:LayerNorm
  val aluOpId     = UInt(cfg.aluCfg.opIdW bits)
  val sfuFuncId   = UInt(cfg.sfuCfg.funcIdW bits)
  val redKindId   = UInt(cfg.reduceCfg.kindIdW bits)
  val numRows     = UInt(cfg.rowsW bits)     // number of rows (for Softmax/LayerNorm) or output items (for ReducePool)
  val rowElems    = UInt(cfg.rowElemsW bits) // elements per row / window beats per reduce item
  val shift       = UInt(cfg.shiftW bits)    // LeakyReLU shift or AvgPool/LayerNorm shift
  val avgMul      = UInt(cfg.reduceCfg.avgMulW bits) // 0 for pow2 shift path; else reciprocal mul / float 1/N bits
  val acrossLanes = Bool()                   // ReducePool: collapse vecLanes -> scalar vs per-lane pooling
}

object VectorCoreModeCode {
  val ALU        = 0
  val SFU        = 1
  val REDUCE     = 2
  val SOFTMAX    = 3
  val LAYERNORM  = 4
}

/**
 * Unified Vector + Special Function Engine (`VectorSfuCore`).
 *
 * Combines ONE `VectorAluUnit`, ONE multi-page `SharedSfuUnit`, ONE `ReducePoolUnit`,
 * and ONE single-row `rowMem` BSRAM (`maxRowBeats` words) to execute element-wise ops,
 * non-linear LUT/`Alg+LUT` functions, window pooling, and multi-pass `Softmax1D` & `LayerNorm1D`
 * without per-layer operator duplication.
 */
case class VectorSfuCore[T <: Data](
  dataType: HardType[T],
  cfg: VectorSfuCoreConfig
) extends Component {

  private val lanes   = cfg.vecLanes
  private val bitW    = dataType.getBitsWidth
  private val isFloat = dataType().isInstanceOf[FloatML]

  val io = new Bundle {
    val cmd       = slave(Stream(VectorSfuCmd(cfg)))
    val inX       = slave(Stream(Vec(dataType, lanes)))
    val inAuxA    = slave(Stream(Vec(dataType, lanes))) // aux operand A (binary ALU) or not used (set valid=True unused)
    val inAuxB    = slave(Stream(Vec(dataType, lanes))) // aux operand B (ScaleAdd)
    val paramWrEn = spinal.core.in(Bool())              // LayerNorm gamma/beta loader
    val paramAddr = spinal.core.in(UInt(cfg.rowAddrW bits))
    val gammaIn   = spinal.core.in(Vec(dataType, lanes))
    val betaIn    = spinal.core.in(Vec(dataType, lanes))
    val out       = master(Stream(Vec(dataType, lanes)))
    val busy      = spinal.core.out(Bool())
    val done      = spinal.core.out(Bool())
  }

  val alu = VectorAluUnit(dataType, cfg.aluCfg)
  val sfu = SharedSfuUnit(dataType, cfg.sfuCfg)
  val red = ReducePoolUnit(dataType, cfg.reduceCfg)

  val rowMem   = Mem(Vec(dataType, lanes), cfg.maxRowBeats)
  val gammaMem = Mem(Vec(dataType, lanes), cfg.maxRowBeats)
  val betaMem  = Mem(Vec(dataType, lanes), cfg.maxRowBeats)

  when(io.paramWrEn) {
    gammaMem.write(io.paramAddr, io.gammaIn)
    betaMem.write(io.paramAddr, io.betaIn)
  }

  val cmdReg = Reg(VectorSfuCmd(cfg))
  cmdReg.mode.init(0)
  cmdReg.aluOpId.init(0)
  cmdReg.sfuFuncId.init(0)
  cmdReg.redKindId.init(0)
  cmdReg.numRows.init(1)
  cmdReg.rowElems.init(lanes)
  cmdReg.shift.init(0)
  cmdReg.avgMul.init(0)
  cmdReg.acrossLanes.init(False)

  val rowBeatsReg  = Reg(UInt(cfg.rowBeatsW bits)) init (1)
  val lastMaskReg  = Reg(Bits(lanes bits)) init (B((1 << lanes) - 1, lanes bits))
  val rowCnt       = Reg(UInt(cfg.rowsW bits)) init (0)
  val beatCnt      = Reg(UInt(cfg.rowBeatsW bits)) init (0)
  val scalarReg    = Reg(dataType) init (dataType().getZero)
  val scalarVarReg = Reg(dataType) init (dataType().getZero)
  val donePulse    = RegInit(False)
  donePulse       := False
  io.done         := donePulse

  // Epsilon for LayerNorm1D variance stability (matches LayerNorm1D.scala:183-200)
  val epsVal: T = (dataType() match {
    case f: FloatML =>
      val epsEnc = MathLUTs.floatEncodeFn(f.expBits, f.mantBits)(1e-5)
      val epsLit: BigInt = if (epsEnc != 0) epsEnc else BigInt(1 << f.mantBits)
      val ef = FloatML(f.expBits, f.mantBits)
      ef.assignFromBits(B(epsLit, bitW bits))
      ef
    case _: SInt => S(0, bitW bits)
    case _: UInt => U(0, bitW bits)
    case _       => dataType().getZero
  }).asInstanceOf[T]

  // Shared memory read/write control
  val rowWrEn   = Bool()
  val rowWrAddr = UInt(cfg.rowAddrW bits)
  val rowWrData = Vec(dataType, lanes)
  val rowRdEn   = Bool()
  val rowRdAddr = UInt(cfg.rowAddrW bits)

  rowWrEn   := False
  rowWrAddr := 0
  rowWrData := Vec(dataType().getZero, lanes)
  rowRdEn   := False
  rowRdAddr := 0

  when(rowWrEn) {
    rowMem.write(rowWrAddr, rowWrData)
  }
  val rowMemRd   = rowMem.readSync(rowRdAddr, enable = rowRdEn)
  val gammaMemRd = gammaMem.readSync(rowRdAddr, enable = rowRdEn)
  val betaMemRd  = betaMem.readSync(rowRdAddr, enable = rowRdEn)

  // Default unit handshakes (overridden per FSM state)
  io.inX.ready    := False
  io.inAuxA.ready := False
  io.inAuxB.ready := False
  io.out.valid    := False
  io.out.payload  := Vec(dataType().getZero, lanes)

  alu.io.in.valid       := False
  alu.io.in.payload.opId := cmdReg.aluOpId
  alu.io.in.payload.x   := Vec(dataType().getZero, lanes)
  alu.io.in.payload.a   := Vec(dataType().getZero, lanes)
  alu.io.in.payload.b   := Vec(dataType().getZero, lanes)
  alu.io.in.payload.shift := cmdReg.shift
  alu.io.out.ready      := False

  sfu.io.funcId   := cmdReg.sfuFuncId
  sfu.io.in.valid := False
  sfu.io.in.payload := Vec(dataType().getZero, lanes)
  sfu.io.out.ready := False

  red.io.in.valid              := False
  red.io.in.payload.kindId     := cmdReg.redKindId
  red.io.in.payload.data       := Vec(dataType().getZero, lanes)
  red.io.in.payload.validMask  := B((1 << lanes) - 1, lanes bits)
  red.io.in.payload.isFirst    := False
  red.io.in.payload.isLast     := False
  red.io.in.payload.acrossLanes := cmdReg.acrossLanes
  red.io.in.payload.avgShift   := cmdReg.shift.resized
  red.io.in.payload.avgMul     := cmdReg.avgMul
  red.io.out.ready             := False

  val cmdReadyReg = Bool()
  cmdReadyReg := False
  io.cmd.ready := cmdReadyReg
  io.busy      := !cmdReadyReg

  // Direct stream counters
  val inFiredCnt  = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)
  val outFiredCnt = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)
  val totalBeats  = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)

  // Pipeline read issue flags for rowMem -> unit streaming passes
  val rdDataValid = RegInit(False)
  val rdBeatIdx   = Reg(UInt(cfg.rowAddrW bits)) init (0)

  val fsm = new StateMachine {
    val stateIdle: State = new State with EntryPoint {
      whenIsActive {
        cmdReadyReg := True
        when(io.cmd.fire) {
          val beats = ((io.cmd.payload.rowElems +^ U(lanes - 1)) / U(lanes)).resize(cfg.rowBeatsW)
          val rem   = (io.cmd.payload.rowElems % U(lanes)).resize(log2Up(lanes max 2))
          val maskFull = B((1 << lanes) - 1, lanes bits)
          val maskTail = Bits(lanes bits)
          for (l <- 0 until lanes) {
            maskTail(l) := Mux(rem === 0, True, U(l, log2Up(lanes max 2) bits) < rem)
          }
          cmdReg      := io.cmd.payload
          rowBeatsReg := beats
          lastMaskReg := maskTail
          rowCnt      := 0
          beatCnt     := 0
          inFiredCnt  := 0
          outFiredCnt := 0
          rdDataValid := False
          totalBeats  := (io.cmd.payload.numRows * beats).resized

          switch(io.cmd.payload.mode) {
            is(VectorCoreModeCode.ALU)       { goto(stateDirectAlu) }
            is(VectorCoreModeCode.SFU)       { goto(stateDirectSfu) }
            is(VectorCoreModeCode.REDUCE)    { goto(stateDirectReduce) }
            is(VectorCoreModeCode.SOFTMAX)   { goto(stateSmLoadMax) }
            is(VectorCoreModeCode.LAYERNORM) { goto(stateLnLoadSum) }
          }
        }
      }
    }

    // =========================================================================
    // 1. Direct Element-wise ALU (`numRows * ceil(rowElems / vecLanes)` beats)
    // =========================================================================
    val stateDirectAlu: State = new State {
      whenIsActive {
        val needA = Bool()
        val needB = Bool()
        needA := False
        needB := False
        for (op <- Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd, VecAluOp.Div)) {
          if (cfg.aluCfg.has(op)) {
            when(cmdReg.aluOpId === cfg.aluCfg.opIndex(op)) { needA := True }
          }
        }
        if (cfg.aluCfg.has(VecAluOp.ScaleAdd)) {
          when(cmdReg.aluOpId === cfg.aluCfg.opIndex(VecAluOp.ScaleAdd)) { needB := True }
        }

        val issueMore = inFiredCnt < totalBeats
        val auxReady  = (!needA || io.inAuxA.valid) && (!needB || io.inAuxB.valid)
        val inGo      = issueMore && io.inX.valid && auxReady && alu.io.in.ready

        alu.io.in.valid       := issueMore && io.inX.valid && auxReady
        alu.io.in.payload.opId := cmdReg.aluOpId
        alu.io.in.payload.x   := io.inX.payload
        alu.io.in.payload.a   := Mux(needA, io.inAuxA.payload, Vec(dataType().getZero, lanes))
        alu.io.in.payload.b   := Mux(needB, io.inAuxB.payload, Vec(dataType().getZero, lanes))

        io.inX.ready    := issueMore && auxReady && alu.io.in.ready
        io.inAuxA.ready := issueMore && needA && io.inX.valid && (!needB || io.inAuxB.valid) && alu.io.in.ready
        io.inAuxB.ready := issueMore && needB && io.inX.valid && (!needA || io.inAuxA.valid) && alu.io.in.ready

        when(inGo) { inFiredCnt := inFiredCnt + 1 }

        io.out          <> alu.io.out
        when(io.out.fire) {
          val nextOut = outFiredCnt + 1
          outFiredCnt := nextOut
          when(nextOut === totalBeats) {
            donePulse := True
            goto(stateIdle)
          }
        }
      }
    }

    // =========================================================================
    // 2. Direct SFU (`SharedSfuUnit`, multi-page BSRAM)
    // =========================================================================
    val stateDirectSfu: State = new State {
      whenIsActive {
        val issueMore = inFiredCnt < totalBeats
        sfu.io.funcId     := cmdReg.sfuFuncId
        sfu.io.in.valid   := issueMore && io.inX.valid
        sfu.io.in.payload := io.inX.payload
        io.inX.ready      := issueMore && sfu.io.in.ready
        when(sfu.io.in.fire) { inFiredCnt := inFiredCnt + 1 }

        io.out <> sfu.io.out
        when(io.out.fire) {
          val nextOut = outFiredCnt + 1
          outFiredCnt := nextOut
          when(nextOut === totalBeats) {
            donePulse := True
            goto(stateIdle)
          }
        }
      }
    }

    // =========================================================================
    // 3. Direct ReducePool (`numRows` windows, each `ceil(rowElems / lanes)` beats)
    // =========================================================================
    val stateDirectReduce: State = new State {
      whenIsActive {
        val issueMore = inFiredCnt < totalBeats
        val isFirstB  = beatCnt === 0
        val isLastB   = beatCnt === (rowBeatsReg - 1)
        val maskFull  = B((1 << lanes) - 1, lanes bits)

        red.io.in.valid               := issueMore && io.inX.valid
        red.io.in.payload.kindId      := cmdReg.redKindId
        red.io.in.payload.data        := io.inX.payload
        red.io.in.payload.validMask   := Mux(isLastB, lastMaskReg, maskFull)
        red.io.in.payload.isFirst     := isFirstB
        red.io.in.payload.isLast      := isLastB
        red.io.in.payload.acrossLanes := cmdReg.acrossLanes
        red.io.in.payload.avgShift    := cmdReg.shift.resized
        red.io.in.payload.avgMul      := cmdReg.avgMul
        io.inX.ready                  := issueMore && red.io.in.ready

        when(red.io.in.fire) {
          inFiredCnt := inFiredCnt + 1
          beatCnt    := Mux(isLastB, U(0, cfg.rowBeatsW bits), (beatCnt + 1).resized)
        }

        io.out <> red.io.out
        when(io.out.fire) {
          val nextOut = outFiredCnt + 1
          outFiredCnt := nextOut
          when(nextOut === cmdReg.numRows.resized) {
            donePulse := True
            goto(stateIdle)
          }
        }
      }
    }

    // =========================================================================
    // 4. Softmax1D micro-sequence (4 passes reusing rowMem + ALU + SFU + Reduce)
    // =========================================================================
    val stateSmLoadMax: State = new State {
      onEntry { beatCnt := 0 }
      whenIsActive {
        if (cfg.enableSoftmax) {
          val isFirstB = beatCnt === 0
          val isLastB  = beatCnt === (rowBeatsReg - 1)
          val maskFull = B((1 << lanes) - 1, lanes bits)

          red.io.in.valid               := io.inX.valid && (beatCnt < rowBeatsReg)
          red.io.in.payload.kindId      := cfg.reduceCfg.kindIndex(ReduceOpKind.Max)
          red.io.in.payload.data        := io.inX.payload
          red.io.in.payload.validMask   := Mux(isLastB, lastMaskReg, maskFull)
          red.io.in.payload.isFirst     := isFirstB
          red.io.in.payload.isLast      := isLastB
          red.io.in.payload.acrossLanes := True
          red.io.in.payload.avgShift    := 0
          red.io.in.payload.avgMul      := 0
          io.inX.ready                  := red.io.in.ready && (beatCnt < rowBeatsReg)

          when(io.inX.fire) {
            rowWrEn   := True
            rowWrAddr := beatCnt.resize(cfg.rowAddrW)
            rowWrData := io.inX.payload
            beatCnt   := beatCnt + 1
          }

          red.io.out.ready := True
          when(red.io.out.fire) {
            scalarReg := red.io.out.payload(0)
            goto(stateSmExpSum)
          }
        }
      }
    }

    val stateSmExpSum: State = new State {
      onEntry { beatCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableSoftmax) {
          // Issue synchronous rowMem read -> ALU(Sub max) -> SFU(Exp) -> rowMem + Reduce(Sum)
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn   := True
            rowRdAddr := beatCnt.resize(cfg.rowAddrW)
            rdBeatIdx := beatCnt.resize(cfg.rowAddrW)
            beatCnt   := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Sub)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := Vec.fill(lanes)(scalarReg)

          // Connect ALU output -> SFU(Exp)
          sfu.io.funcId     := cfg.sfuCfg.funcIndex(SfuFunc.Exp)
          sfu.io.in.valid   := alu.io.out.valid
          sfu.io.in.payload := alu.io.out.payload
          alu.io.out.ready  := sfu.io.in.ready

          val expIsFirst = outFiredCnt === 0
          val expIsLast  = outFiredCnt === (rowBeatsReg - 1).resized
          val maskFull   = B((1 << lanes) - 1, lanes bits)

          red.io.in.valid               := sfu.io.out.valid
          red.io.in.payload.kindId      := cfg.reduceCfg.kindIndex(ReduceOpKind.Sum)
          red.io.in.payload.data        := sfu.io.out.payload
          red.io.in.payload.validMask   := Mux(expIsLast, lastMaskReg, maskFull)
          red.io.in.payload.isFirst     := expIsFirst
          red.io.in.payload.isLast      := expIsLast
          red.io.in.payload.acrossLanes := True
          red.io.in.payload.avgShift    := 0
          red.io.in.payload.avgMul      := 0
          sfu.io.out.ready              := red.io.in.ready

          when(sfu.io.out.fire) {
            rowWrEn     := True
            rowWrAddr   := outFiredCnt.resize(cfg.rowAddrW)
            rowWrData   := sfu.io.out.payload
            outFiredCnt := outFiredCnt + 1
          }

          red.io.out.ready := True
          when(red.io.out.fire) {
            scalarReg   := red.io.out.payload(0) // sum(exp)
            outFiredCnt := 0
            goto(stateSmRecip)
          }
        }
      }
      onExit { outFiredCnt := 0; rdDataValid := False }
    }

    val stateSmRecip: State = new State {
      onEntry { beatCnt := 0 }
      whenIsActive {
        if (cfg.enableSoftmax) {
          sfu.io.funcId       := cfg.sfuCfg.funcIndex(SfuFunc.Reciprocal)
          sfu.io.in.valid     := beatCnt === 0
          sfu.io.in.payload(0) := scalarReg
          when(sfu.io.in.fire) { beatCnt := 1 }

          sfu.io.out.ready := True
          when(sfu.io.out.fire) {
            scalarReg := sfu.io.out.payload(0) // 1 / sum
            goto(stateSmMulOut)
          }
        }
      }
    }

    val stateSmMulOut: State = new State {
      onEntry { beatCnt := 0; outFiredCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableSoftmax) {
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn     := True
            rowRdAddr   := beatCnt.resize(cfg.rowAddrW)
            beatCnt     := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Mul)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := Vec.fill(lanes)(scalarReg)

          io.out <> alu.io.out
          when(io.out.fire) {
            val nextOut = outFiredCnt + 1
            outFiredCnt := nextOut
            when(nextOut === rowBeatsReg.resized) {
              val nextRow = rowCnt + 1
              rowCnt := nextRow
              when(nextRow === cmdReg.numRows) {
                donePulse := True
                goto(stateIdle)
              } otherwise {
                goto(stateSmLoadMax)
              }
            }
          }
        }
      }
      onExit { rdDataValid := False }
    }

    // =========================================================================
    // 5. LayerNorm1D micro-sequence (4 passes on rowMem + gammaMem + betaMem)
    // =========================================================================
    val stateLnLoadSum: State = new State {
      onEntry { beatCnt := 0 }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          val isFirstB = beatCnt === 0
          val isLastB  = beatCnt === (rowBeatsReg - 1)
          val maskFull = B((1 << lanes) - 1, lanes bits)

          red.io.in.valid               := io.inX.valid && (beatCnt < rowBeatsReg)
          red.io.in.payload.kindId      := cfg.reduceCfg.kindIndex(ReduceOpKind.Sum)
          red.io.in.payload.data        := io.inX.payload
          red.io.in.payload.validMask   := Mux(isLastB, lastMaskReg, maskFull)
          red.io.in.payload.isFirst     := isFirstB
          red.io.in.payload.isLast      := isLastB
          red.io.in.payload.acrossLanes := True
          red.io.in.payload.avgShift    := cmdReg.shift.resized // log2(channels) or reciprocal shift -> mean
          red.io.in.payload.avgMul      := cmdReg.avgMul
          io.inX.ready                  := red.io.in.ready && (beatCnt < rowBeatsReg)

          when(io.inX.fire) {
            rowWrEn   := True
            rowWrAddr := beatCnt.resize(cfg.rowAddrW)
            rowWrData := io.inX.payload
            beatCnt   := beatCnt + 1
          }

          red.io.out.ready := True
          when(red.io.out.fire) {
            scalarReg := red.io.out.payload(0) // mean (mu)
            goto(stateLnDiffVar)
          }
        }
      }
    }

    val stateLnDiffVar: State = new State {
      onEntry { beatCnt := 0; outFiredCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          // Subpass A (beatCnt -> rowMem): compute diff = x - mu and store back into rowMem.
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn     := True
            rowRdAddr   := beatCnt.resize(cfg.rowAddrW)
            beatCnt     := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Sub)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := Vec.fill(lanes)(scalarReg)
          alu.io.out.ready       := True

          when(alu.io.out.fire) {
            rowWrEn     := True
            rowWrAddr   := outFiredCnt.resize(cfg.rowAddrW)
            rowWrData   := alu.io.out.payload
            val nextW    = outFiredCnt + 1
            outFiredCnt := nextW
            when(nextW === rowBeatsReg.resized) {
              outFiredCnt := 0
              goto(stateLnSqSum)
            }
          }
        }
      }
      onExit { outFiredCnt := 0; rdDataValid := False }
    }

    val stateLnSqSum: State = new State {
      onEntry { beatCnt := 0; outFiredCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn     := True
            rowRdAddr   := beatCnt.resize(cfg.rowAddrW)
            beatCnt     := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Mul)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := rowMemRd

          val sqIsFirst = outFiredCnt === 0
          val sqIsLast  = outFiredCnt === (rowBeatsReg - 1).resized
          val maskFull  = B((1 << lanes) - 1, lanes bits)

          red.io.in.valid               := alu.io.out.valid
          red.io.in.payload.kindId      := cfg.reduceCfg.kindIndex(ReduceOpKind.Sum)
          red.io.in.payload.data        := alu.io.out.payload
          red.io.in.payload.validMask   := Mux(sqIsLast, lastMaskReg, maskFull)
          red.io.in.payload.isFirst     := sqIsFirst
          red.io.in.payload.isLast      := sqIsLast
          red.io.in.payload.acrossLanes := True
          red.io.in.payload.avgShift    := cmdReg.shift.resized // log2(channels) or reciprocal shift -> variance
          red.io.in.payload.avgMul      := cmdReg.avgMul
          alu.io.out.ready              := red.io.in.ready

          when(alu.io.out.fire) { outFiredCnt := outFiredCnt + 1 }

          red.io.out.ready := True
          when(red.io.out.fire) {
            scalarVarReg := red.io.out.payload(0)
            outFiredCnt  := 0
            goto(stateLnRsqrt)
          }
        }
      }
      onExit { outFiredCnt := 0; rdDataValid := False }
    }

    val stateLnRsqrt: State = new State {
      onEntry { beatCnt := 0 }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          // Step 1: var + eps via ALU(Add); Step 2: Rsqrt via SFU
          alu.io.in.valid        := beatCnt === 0
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Add)
          alu.io.in.payload.x(0) := scalarVarReg
          alu.io.in.payload.a(0) := epsVal
          when(alu.io.in.fire) { beatCnt := 1 }

          sfu.io.funcId     := cfg.sfuCfg.funcIndex(SfuFunc.Rsqrt)
          sfu.io.in.valid   := alu.io.out.valid
          sfu.io.in.payload := alu.io.out.payload
          alu.io.out.ready  := sfu.io.in.ready

          sfu.io.out.ready := True
          when(sfu.io.out.fire) {
            scalarReg := sfu.io.out.payload(0) // invStdDev
            goto(stateLnNormPass)
          }
        }
      }
    }

    val stateLnNormPass: State = new State {
      onEntry { beatCnt := 0; outFiredCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn     := True
            rowRdAddr   := beatCnt.resize(cfg.rowAddrW)
            beatCnt     := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.Mul)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := Vec.fill(lanes)(scalarReg)
          alu.io.out.ready       := True

          when(alu.io.out.fire) {
            rowWrEn     := True
            rowWrAddr   := outFiredCnt.resize(cfg.rowAddrW)
            rowWrData   := alu.io.out.payload // normalized = diff * invStdDev
            val nextW    = outFiredCnt + 1
            outFiredCnt := nextW
            when(nextW === rowBeatsReg.resized) {
              outFiredCnt := 0
              goto(stateLnAffineOut)
            }
          }
        }
      }
      onExit { outFiredCnt := 0; rdDataValid := False }
    }

    val stateLnAffineOut: State = new State {
      onEntry { beatCnt := 0; outFiredCnt := 0; rdDataValid := False }
      whenIsActive {
        if (cfg.enableLayerNorm) {
          val canStep = (beatCnt < rowBeatsReg) && (!rdDataValid || alu.io.in.ready)
          when(canStep) {
            rowRdEn     := True
            rowRdAddr   := beatCnt.resize(cfg.rowAddrW)
            beatCnt     := beatCnt + 1
            rdDataValid := True
          } elsewhen(rdDataValid && alu.io.in.fire) {
            rdDataValid := False
          }

          alu.io.in.valid        := rdDataValid
          alu.io.in.payload.opId := cfg.aluCfg.opIndex(VecAluOp.ScaleAdd)
          alu.io.in.payload.x    := rowMemRd
          alu.io.in.payload.a    := gammaMemRd
          alu.io.in.payload.b    := betaMemRd

          io.out <> alu.io.out
          when(io.out.fire) {
            val nextOut = outFiredCnt + 1
            outFiredCnt := nextOut
            when(nextOut === rowBeatsReg.resized) {
              val nextRow = rowCnt + 1
              rowCnt := nextRow
              when(nextRow === cmdReg.numRows) {
                donePulse := True
                goto(stateIdle)
              } otherwise {
                goto(stateLnLoadSum)
              }
            }
          }
        }
      }
      onExit { rdDataValid := False }
    }
  }
}
