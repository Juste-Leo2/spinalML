// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinalML.dtypes.I8
import spinalML.engine._

/**
 * Formal verification of [[VectorSfuCore]] control FSM, exact streaming beat conservation,
 * `busy`/`cmd.ready` handshakes, and `rowMem` address bounds across ALU, SFU, and Reduce paths.
 */
class VectorSfuCoreFormal extends Component {
  val cfg = VectorSfuCoreConfig(
    vecLanes = 1,
    maxRowElems = 2,
    maxRows = 2,
    enabledAluOps = Seq(VecAluOp.Add, VecAluOp.Relu),
    enabledSfuFuncs = Seq(SfuFunc.Sigmoid),
    enabledReduceKinds = Seq(ReduceOpKind.Max),
    enableSoftmax = false,
    enableLayerNorm = false
  )
  val dut = FormalDut(VectorSfuCore(I8(), cfg))

  anyseq(dut.io.cmd.valid)
  anyseq(dut.io.cmd.payload)
  anyseq(dut.io.inX.valid)
  dut.io.inX.payload.foreach(_ := 0)
  anyseq(dut.io.inAuxA.valid)
  dut.io.inAuxA.payload.foreach(_ := 0)
  dut.io.inAuxB.valid := False
  dut.io.inAuxB.payload.foreach(_ := 0)
  dut.io.paramWrEn := False
  dut.io.paramAddr := 0
  dut.io.gammaIn.foreach(_ := 0)
  dut.io.betaIn.foreach(_ := 0)
  anyseq(dut.io.out.ready)

  val totalBeats  = dut.totalBeats.pull()
  val inFiredCnt  = dut.inFiredCnt.pull()
  val outFiredCnt = dut.outFiredCnt.pull()
  val rowWrEn     = dut.rowWrEn.pull()
  val rowWrAddr   = dut.rowWrAddr.pull()

  assumeInitial(clockDomain.isResetActive)

  when(dut.io.cmd.valid) {
    assume(dut.io.cmd.payload.mode <= VectorCoreModeCode.REDUCE)
    assume(dut.io.cmd.payload.aluOpId <= 1)
    assume(dut.io.cmd.payload.sfuFuncId === 0)
    assume(dut.io.cmd.payload.redKindId === 0)
    assume(dut.io.cmd.payload.numRows >= 1 && dut.io.cmd.payload.numRows <= 2)
    assume(dut.io.cmd.payload.rowElems >= 1 && dut.io.cmd.payload.rowElems <= 2)
    assume(!dut.io.cmd.payload.acrossLanes)
  }
  when(pastValid() && past(dut.io.cmd.valid) && !past(dut.io.cmd.ready)) {
    assume(dut.io.cmd.valid)
    assume(dut.io.cmd.payload === past(dut.io.cmd.payload))
  }
  when(pastValid() && past(dut.io.inX.valid) && !past(dut.io.inX.ready)) {
    assume(dut.io.inX.valid)
  }
  when(pastValid() && past(dut.io.inAuxA.valid) && !past(dut.io.inAuxA.ready)) {
    assume(dut.io.inAuxA.valid)
  }

  val streamActive = RegInit(False)
  val expBeats     = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)
  val inSeen       = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)
  val outSeen      = Reg(UInt(cfg.rowElemsW + cfg.rowsW bits)) init (0)

  when(dut.io.cmd.fire) {
    val isStream = (dut.io.cmd.payload.mode === VectorCoreModeCode.ALU) || (dut.io.cmd.payload.mode === VectorCoreModeCode.SFU)
    streamActive := isStream
    expBeats     := (dut.io.cmd.payload.numRows * dut.io.cmd.payload.rowElems).resized
    inSeen       := 0
    outSeen      := 0
  } elsewhen (dut.io.done) {
    streamActive := False
  }
  when(dut.io.inX.fire && streamActive) { inSeen := inSeen + 1 }
  when(dut.io.out.fire && streamActive) { outSeen := outSeen + 1 }

  when(pastValid()) {
    assert(dut.io.busy === !dut.io.cmd.ready)
    when(rowWrEn) {
      assert(rowWrAddr.resize(cfg.rowBeatsW) < cfg.maxRowBeats)
    }
    when(streamActive) {
      assert(inFiredCnt <= totalBeats)
      assert(outFiredCnt <= totalBeats)
      when(dut.io.done) {
        assert(inSeen === expBeats)
        assert(outSeen === expBeats)
      }
    }
    when(past(dut.io.out.valid) && !past(dut.io.out.ready)) {
      assert(dut.io.out.valid)
    }
  }

  cover(streamActive && dut.io.done && expBeats >= 2)
  cover(dut.io.cmd.fire && dut.io.cmd.payload.mode === VectorCoreModeCode.REDUCE)
}

object VectorSfuCoreFormal {
  def main(args: Array[String]): Unit = {
    FormalConfig
      .withSymbiYosys
      .withBMC(8)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.cvc4)))
      .workspacePath("formal")
      .doVerify(new VectorSfuCoreFormal, "vector_sfu_core_formal")
  }
}
