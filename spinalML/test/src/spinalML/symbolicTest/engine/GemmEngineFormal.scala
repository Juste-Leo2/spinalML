// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinalML.dtypes.{I8, I32}
import spinalML.engine.{GemmEngine, GemmEngineConfig}

/**
 * Formal verification of [[GemmEngine]] tile control, SRAM read bounds, FIFO slot
 * reservation, `emitOut=false` suppression, and exact output beat count.
 */
class GemmEngineFormal extends Component {
  val cfg = GemmEngineConfig(macN = 2, macK = 2, outLanes = 1, maxTileM = 2, maxTileN = 2, maxTileK = 4, pipelineTree = false)
  val dut = FormalDut(GemmEngine(I8(), I32(), cfg))

  anyseq(dut.io.cmd.valid)
  anyseq(dut.io.cmd.payload)
  // Tie operand values to zero to verify control/handshake paths without DSP SAT bit-blasting
  dut.io.aPort.data.foreach(_ := 0)
  dut.io.wPort.data.foreach(_.foreach(_ := 0))
  anyseq(dut.io.out.ready)

  val accDoneGroups = dut.accDoneGroups.pull()
  val totalGroups   = dut.totalGroups.pull()
  val inFlightLastK = dut.inFlightLastK.pull()
  val cmdRegEmitOut = dut.cmdReg.emitOut.pull()

  assumeInitial(clockDomain.isResetActive)

  when(dut.io.cmd.valid) {
    assume(dut.io.cmd.payload.curM >= 1 && dut.io.cmd.payload.curM <= cfg.maxTileM)
    assume(dut.io.cmd.payload.curN >= 1 && dut.io.cmd.payload.curN <= cfg.maxTileN)
    assume(dut.io.cmd.payload.curChunksK >= 1 && dut.io.cmd.payload.curChunksK <= cfg.maxChunksK)
  }
  when(pastValid() && past(dut.io.cmd.valid) && !past(dut.io.cmd.ready)) {
    assume(dut.io.cmd.valid)
    assume(dut.io.cmd.payload === past(dut.io.cmd.payload))
  }

  // Track exact expected output beats (`curM * curN` for outLanes=1 when emitOut=true)
  val activeCmd    = RegInit(False)
  val expOutBeats  = Reg(UInt(6 bits)) init (0)
  val seenOutBeats = Reg(UInt(6 bits)) init (0)
  val emitEn       = RegInit(False)

  when(dut.io.cmd.fire) {
    activeCmd    := True
    emitEn       := dut.io.cmd.payload.emitOut
    expOutBeats  := Mux(dut.io.cmd.payload.emitOut, (dut.io.cmd.payload.curM * dut.io.cmd.payload.curN).resized, U(0, 6 bits))
    seenOutBeats := 0
  } elsewhen (dut.io.done) {
    activeCmd := False
  }
  when(dut.io.out.fire) {
    seenOutBeats := seenOutBeats + 1
  }

  when(pastValid()) {
    assert(dut.io.busy === !dut.io.cmd.ready)
    // SRAM read bounds
    when(dut.io.aPort.valid) {
      assert(dut.io.aPort.row.resize(4 bits) < cfg.maxTileM)
      assert(dut.io.aPort.kChunk.resize(4 bits) < cfg.maxChunksK)
    }
    when(dut.io.wPort.valid) {
      assert(dut.io.wPort.addr.resize(4 bits) < (cfg.maxNGrps * cfg.maxChunksK))
    }
    // Non-emitting K-tiles must never assert io.out.valid
    when(activeCmd && !emitEn) {
      assert(!dut.io.out.valid)
    }
    // Out FIFO reservation never overflows
    assert(inFlightLastK <= 8)
    // Output count exact on done pulse
    when(dut.io.done) {
      assert(accDoneGroups === totalGroups)
      assert(seenOutBeats === expOutBeats)
    }
  }

  cover(activeCmd && emitEn && dut.io.done && expOutBeats >= 2)
  cover(activeCmd && !emitEn && dut.io.done)
}

object GemmEngineFormal {
  def main(args: Array[String]): Unit = {
    FormalConfig
      .withSymbiYosys
      .withBMC(10)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.cvc4)))
      .workspacePath("formal")
      .doVerify(new GemmEngineFormal, "gemm_engine_formal")
  }
}
