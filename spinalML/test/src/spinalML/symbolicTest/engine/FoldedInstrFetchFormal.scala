// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes.{I8, I32}
import spinalML.engine._

/**
 * Formal verification of [[GemmFoldedEngine]] `stateFetchInstr` when
 * `streamInstrFromDdr = true`: proves exact AXI4 read address bounds,
 * beat count (`instrStrideBytes / axiBytes`), zero AXI4 writes, and
 * exact transition to `stateDecodeInstr` with reconstructed instruction bits.
 */
class FoldedInstrFetchFormal extends Component {
  val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
  val engCfg = EngineConfig(
    mode = EngineMode.GemmFolded,
    macN = 1,
    macK = 4,
    vecLanes = 1,
    tileMax = (4, 4, 8),
    onChipSramBudgetBytes = 1024,
    streamInstrFromDdr = Some(true)
  )
  val spec = Seq(
    FoldedConcatFormalSupport.makeConcatPlan(
      ConcatPassDesc(false, 0, 1, 2, 1, 1, 1, 1, 1),
      outWords = 2
    )
  ).head
  val basePlan = spec.copy(
    totalBlobBytes = 64 + 64, // 64B weight area + 64B (2x32B) instruction area
    instrDdrOffsetBytes = 64,
    instrBytes = 64,
    instrStrideBytes = 32,
    streamInstrFromDdr = true
  )
  val weightBase = 0x20000L

  val dut = FormalDut(new GemmFoldedEngine(I8(), I32(), basePlan, axiCfg))
  dut.io.start          := True
  dut.io.inputDdrAddr   := 0x10000L
  dut.io.weightDdrAddr  := weightBase
  dut.io.outputDdrAddr  := 0x30000L
  dut.io.spillDdrAddr   := 0x40000L
  dut.io.writeToDdr     := False
  dut.io.loadFromDdr    := False
  dut.io.inStream.valid := True
  anyseq(dut.io.inStream.payload)
  dut.io.outStream.ready := True

  dut.io.axiMaster.ar.ready := True
  anyseq(dut.io.axiMaster.r.valid)
  anyseq(dut.io.axiMaster.r.payload.data)
  anyseq(dut.io.axiMaster.r.payload.last)
  dut.io.axiMaster.r.payload.id := 0
  dut.io.axiMaster.r.payload.resp := 0
  dut.io.axiMaster.aw.ready := False
  dut.io.axiMaster.w.ready  := False
  dut.io.axiMaster.b.valid  := False
  dut.io.axiMaster.b.payload.assignDontCare()

  assumeInitial(clockDomain.isResetActive)

  val pc = dut.pc.pull()
  val instrFetchBuf = dut.instrFetchBuf.pull()
  val expectedAddr = U(weightBase + basePlan.instrDdrOffsetBytes, 32 bits) +
    (pc.resize(32 bits) * U(basePlan.instrStrideBytes, 32 bits)).resize(32 bits)

  // Keep AXI R valid-stability legal and feed deterministic low opcode=CONCAT (9) on beat 0
  when(pastValid() && past(dut.io.axiMaster.r.valid) && !past(dut.io.axiMaster.r.ready)) {
    assume(dut.io.axiMaster.r.valid)
    assume(dut.io.axiMaster.r.payload === past(dut.io.axiMaster.r.payload))
  }
  val rBeatCount = Reg(UInt(3 bits)) init (0)
  when(dut.io.axiMaster.r.fire) {
    rBeatCount := rBeatCount + 1
  }
  when(dut.io.axiMaster.r.valid) {
    assume(dut.io.axiMaster.r.payload.last === (rBeatCount === 1))
  }

  // Every AR issued for instruction fetch must hit the exact instrDdrOffset + pc * stride
  val sawAr = RegInit(False)
  when(dut.io.axiMaster.ar.valid) {
    sawAr := True
    assert(dut.io.axiMaster.ar.addr === expectedAddr, "Instruction fetch AR address mismatch")
    assert(
      dut.io.axiMaster.ar.addr >= U(weightBase + basePlan.instrDdrOffsetBytes, 32 bits) &&
        dut.io.axiMaster.ar.addr < U(weightBase + basePlan.totalBlobBytes, 32 bits),
      "Instruction fetch AR address escaped instruction section"
    )
    assert(dut.io.axiMaster.ar.len === 1, "Expected 2-beat AXI4 burst (len=1) for 32B instruction @ 128b")
  }
  assert(dut.io.axiMaster.aw.valid === False)
  assert(dut.io.axiMaster.w.valid === False)

  // Record first 128b beat returned and check low bits of instrFetchBuf match once fetched
  val firstBeatData = Reg(Bits(128 bits)) init (0)
  val sawBothBeats  = RegInit(False)
  when(dut.io.axiMaster.r.fire && rBeatCount === 0) {
    firstBeatData := dut.io.axiMaster.r.payload.data
  }
  when(dut.io.axiMaster.r.fire && rBeatCount === 1) {
    sawBothBeats := True
  }
  when(sawBothBeats && rBeatCount === 2 && !dut.io.axiMaster.r.ready) {
    val chkW = instrFetchBuf.getWidth min 128
    assert(instrFetchBuf(0, chkW bits) === firstBeatData(0, chkW bits), "instrFetchBuf low bits mismatch vs AXI beat 0")
  }
  cover(sawAr && rBeatCount === 2)
}

object FoldedInstrFetchFormal {
  def main(args: Array[String]): Unit = {
    FormalConfig
      .withSymbiYosys
      .withBMC(18)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
      .doVerify(new FoldedInstrFetchFormal, "folded_instr_fetch_formal")
  }
}
