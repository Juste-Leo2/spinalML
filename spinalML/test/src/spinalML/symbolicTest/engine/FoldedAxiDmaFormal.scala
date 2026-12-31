// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinal.lib.bus.amba4.axi._
import spinalML.engine.{FoldedAxiReader, FoldedAxiWriter}

/**
 * Formal verification of [[FoldedAxiReader]] AXI4 burst-splitting, 4 KiB page bounds,
 * address contiguity, and exact beat conservation.
 */
class FoldedAxiReaderFormal extends Component {
  val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
  val dut    = FormalDut(FoldedAxiReader(axiCfg, maxBurstBeats = 2))

  anyseq(dut.io.cmd.valid)
  anyseq(dut.io.cmd.payload)
  anyseq(dut.io.axi.ar.ready)
  anyseq(dut.io.axi.r.valid)
  anyseq(dut.io.axi.r.payload)
  anyseq(dut.io.data.ready)

  val remaining   = dut.remaining.pull()
  val burstRemain = dut.burstRemain.pull()
  val beatsToBnd  = dut.beatsToBoundary.pull()
  val addrReg     = dut.addrReg.pull()
  val arValidReg  = dut.arValidReg.pull()
  val arAddrReg   = dut.arAddrReg.pull()
  val arLenReg    = dut.arLenReg.pull()
  val arBeatsReg  = dut.arBeatsReg.pull()

  // Snapshot boundary & total-remaining bounds when AR is staged
  val stagedBeatsToBnd = Reg(UInt(16 bits)) init (0)
  val stagedRemBefore  = Reg(UInt(17 bits)) init (0)
  when(!arValidReg && (remaining =/= 0) && (burstRemain === 0)) {
    stagedBeatsToBnd := beatsToBnd
    stagedRemBefore  := remaining
  }

  assumeInitial(clockDomain.isResetActive)

  // Aligned non-empty bursts obeying standard AXI4 valid-stability contracts
  assume(dut.io.cmd.payload.addr(0, 2 bits) === 0)
  assume(dut.io.cmd.payload.beats >= 1 && dut.io.cmd.payload.beats <= 4)
  when(dut.io.axi.r.valid) { assume(burstRemain =/= 0) }
  when(pastValid() && past(dut.io.cmd.valid) && !past(dut.io.cmd.ready)) {
    assume(dut.io.cmd.valid)
    assume(dut.io.cmd.payload === past(dut.io.cmd.payload))
  }
  when(pastValid() && past(dut.io.axi.r.valid) && !past(dut.io.axi.r.ready)) {
    assume(dut.io.axi.r.valid)
    assume(dut.io.axi.r.payload === past(dut.io.axi.r.payload))
  }

  when(pastValid()) {
    assert(dut.io.cmd.ready === ((remaining === 0) && (burstRemain === 0) && !arValidReg))
    assert(dut.io.axi.ar.valid === arValidReg)
    assert(dut.io.axi.r.ready === dut.io.data.ready)
  }

  // Burst legality & 4 KiB boundary safety
  when(dut.io.axi.ar.valid) {
    assert(dut.io.axi.ar.addr === arAddrReg)
    assert(dut.io.axi.ar.len === arLenReg)
    assert(arBeatsReg >= 1 && arBeatsReg <= stagedRemBefore)
    assert((dut.io.axi.ar.len.expand + 1) === arBeatsReg)
    assert((dut.io.axi.ar.len.expand + 1) <= stagedBeatsToBnd)
    // Address + burst must stay inside the same 4 KiB page
    val startOffset = dut.io.axi.ar.addr(0, 12 bits).resize(13 bits)
    val burstBytes  = ((dut.io.axi.ar.len.expand + 1) << 2).resize(13 bits)
    assert(startOffset + burstBytes <= 4096)
  }

  // Exact R-beat accounting across split bursts
  val targetBeats = Reg(UInt(17 bits)) init (0)
  val rBeatsSeen  = Reg(UInt(17 bits)) init (0)
  val cmdStarted  = RegInit(False)
  when(dut.io.cmd.fire) {
    targetBeats := dut.io.cmd.payload.beats
    rBeatsSeen  := 0
    cmdStarted  := True
  } elsewhen (dut.io.data.fire) {
    rBeatsSeen := rBeatsSeen + 1
  }
  when(cmdStarted && dut.io.cmd.ready && !dut.io.cmd.fire) {
    assert(rBeatsSeen === targetBeats, "Reader returned idle before draining all requested beats")
  }

  cover(cmdStarted && remaining === 0 && burstRemain === 0 && rBeatsSeen === targetBeats && targetBeats >= 3)
}

/**
 * Formal verification of [[FoldedAxiWriter]] AXI4 write burst-splitting, `w.last`,
 * 4 KiB boundary legality, and `b.ready`/busy safety.
 */
class FoldedAxiWriterFormal extends Component {
  val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
  val dut    = FormalDut(FoldedAxiWriter(axiCfg, maxBurstBeats = 2))

  anyseq(dut.io.cmd.valid)
  anyseq(dut.io.cmd.payload)
  anyseq(dut.io.data.valid)
  anyseq(dut.io.data.payload)
  anyseq(dut.io.strb)
  anyseq(dut.io.axi.aw.ready)
  anyseq(dut.io.axi.w.ready)
  anyseq(dut.io.axi.b.valid)
  anyseq(dut.io.axi.b.payload)

  val remaining   = dut.remaining.pull()
  val burstRemain = dut.burstRemain.pull()
  val bPending    = dut.bPending.pull()
  val beatsToBnd  = dut.beatsToBoundary.pull()
  val addrReg     = dut.addrReg.pull()
  val awValidReg  = dut.awValidReg.pull()
  val awAddrReg   = dut.awAddrReg.pull()
  val awLenReg    = dut.awLenReg.pull()
  val awBeatsReg  = dut.awBeatsReg.pull()

  val stagedBeatsToBnd = Reg(UInt(16 bits)) init (0)
  val stagedRemBefore  = Reg(UInt(17 bits)) init (0)
  when(!awValidReg && (remaining =/= 0) && (burstRemain === 0) && !bPending) {
    stagedBeatsToBnd := beatsToBnd
    stagedRemBefore  := remaining
  }

  assumeInitial(clockDomain.isResetActive)

  assume(dut.io.cmd.payload.addr(0, 2 bits) === 0)
  assume(dut.io.cmd.payload.beats >= 1 && dut.io.cmd.payload.beats <= 4)
  when(dut.io.axi.b.valid) { assume(bPending) }
  when(pastValid() && past(dut.io.cmd.valid) && !past(dut.io.cmd.ready)) {
    assume(dut.io.cmd.valid)
    assume(dut.io.cmd.payload === past(dut.io.cmd.payload))
  }
  when(pastValid() && past(dut.io.data.valid) && !past(dut.io.data.ready)) {
    assume(dut.io.data.valid)
    assume(dut.io.data.payload === past(dut.io.data.payload))
    assume(dut.io.strb === past(dut.io.strb))
  }

  when(pastValid()) {
    assert(dut.io.cmd.ready === !dut.io.busy)
    assert(dut.io.axi.aw.valid === awValidReg)
    assert(dut.io.axi.b.ready === bPending)
    when(!dut.io.busy) {
      assert(!dut.io.axi.aw.valid)
      assert(!dut.io.axi.w.valid)
    }
  }

  when(dut.io.axi.aw.valid) {
    assert(dut.io.axi.aw.addr === awAddrReg)
    assert(dut.io.axi.aw.len === awLenReg)
    assert(awBeatsReg >= 1 && awBeatsReg <= stagedRemBefore)
    assert((dut.io.axi.aw.len.expand + 1) === awBeatsReg)
    assert((dut.io.axi.aw.len.expand + 1) <= stagedBeatsToBnd)
    assert(!bPending)
    val startOffset = dut.io.axi.aw.addr(0, 12 bits).resize(13 bits)
    val burstBytes  = ((dut.io.axi.aw.len.expand + 1) << 2).resize(13 bits)
    assert(startOffset + burstBytes <= 4096)
  }

  when(dut.io.axi.w.valid) {
    assert(burstRemain =/= 0)
    assert(dut.io.axi.w.last === (burstRemain === 1))
    assert(dut.io.axi.w.strb === dut.io.strb)
  }

  val targetWBeats = Reg(UInt(17 bits)) init (0)
  val wBeatsSent   = Reg(UInt(17 bits)) init (0)
  val wStarted     = RegInit(False)
  when(dut.io.cmd.fire) {
    targetWBeats := dut.io.cmd.payload.beats
    wBeatsSent   := 0
    wStarted     := True
  } elsewhen (dut.io.axi.w.fire) {
    wBeatsSent := wBeatsSent + 1
  }
  when(wStarted && !dut.io.busy && !dut.io.cmd.fire) {
    assert(wBeatsSent === targetWBeats, "Writer returned idle with unmatched write beat count")
  }

  cover(wStarted && !dut.io.busy && wBeatsSent === targetWBeats && targetWBeats >= 3)
}

object FoldedAxiDmaFormal {
  def main(args: Array[String]): Unit = {
    val cfg = FormalConfig
      .withSymbiYosys
      .withBMC(12)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
    cfg.doVerify(new FoldedAxiReaderFormal, "folded_axi_reader_formal")
    cfg.doVerify(new FoldedAxiWriterFormal, "folded_axi_writer_formal")
  }
}
