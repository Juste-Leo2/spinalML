// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes.{I8, I32}
import spinalML.engine._

/**
 * Formal verification of [[GemmFoldedEngine]] `stateExecConcat` for both
 * `axis=0` word copy and unaligned channel/last-axis (`-1`) row interleaving:
 * proves strict `SRAM_A` read/write bounds (no aliasing of inputs or overflow),
 * zero AXI4 writes, exact output word count on exit, and zero-padding on partial
 * end-of-row flushes.
 */
object FoldedConcatFormalSupport {
  val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
  val engCfg = EngineConfig(
    mode = EngineMode.GemmFolded,
    macN = 1,
    macK = 4,
    vecLanes = 1,
    tileMax = (4, 4, 8),
    onChipSramBudgetBytes = 1024
  )

  def makeConcatPlan(desc: ConcatPassDesc, outWords: Int): FoldedPlan = {
    val prof = FoldedHwProfile(
      engineCfg = engCfg,
      elemBits = 8,
      accBits = 32,
      isFloat = false,
      expBits = 0,
      mantBits = 0,
      wStorageBits = 8,
      sramAWords = 8,
      maxBiasEntries = 4,
      maxRowElems = 8,
      maxRows = 4,
      maxLogWindow = 4,
      addrCfg = AddrGen2DConfig(
        maxHIn = 4, maxWIn = 4, maxHOut = 4, maxWOut = 4,
        maxCChunks = 2, maxKernelH = 2, maxKernelW = 2,
        maxStrideH = 4, maxStrideW = 4, maxPadTop = 2, maxPadLeft = 2,
        maxMemDepth = 8
      ),
      postQuantCfg = PostQuantConfig(
        vecLanes = 1, macK = 4, accBits = 32, outElemBits = 8,
        multBits = 18, maxShiftBits = 6,
        enableBias = false, enableRequant = false, enableRelu = false,
        enableZeroPointOut = false, outFmts = Seq(QuantFmt.I8), rounding = engCfg.rounding
      ),
      vecCfg = VectorSfuCoreConfig(
        vecLanes = 1, maxRowElems = 8, maxRows = 4, maxLogWindow = 4,
        enabledAluOps = Seq(VecAluOp.Add), enabledSfuFuncs = Seq(SfuFunc.Exp),
        enabledReduceKinds = Seq(ReduceOpKind.Max),
        enableSoftmax = false, enableLayerNorm = false,
        rounding = engCfg.rounding, dspConfig = engCfg.dspConfig
      ),
      needW4 = false,
      needVpu = false,
      needPool2d = false,
      needCompact = false,
      needSpillDma = false,
      needBiasScaleLoad = false,
      needLnParamLoad = false
    )
    FoldedPlan(
      inputShape = Seq(1, 4),
      inputBaseWord = 0,
      inputWords = 1,
      outputShape = Seq(outWords, 4),
      outputBaseWord = desc.dstBaseWord,
      outputWords = outWords,
      hwProfile = prof,
      passes = Seq(desc),
      totalBlobBytes = 0,
      totalSpillBytes = 0
    )
  }

  def stubEngineIo(dut: GemmFoldedEngine[_, _]): Unit = {
    // Drive start deterministically so BMC explores Concat execution without idle-delay branching
    dut.io.start         := True
    dut.io.inputDdrAddr  := 0
    dut.io.weightDdrAddr := 0
    dut.io.outputDdrAddr := 0
    dut.io.spillDdrAddr  := 0
    dut.io.writeToDdr    := False
    dut.io.loadFromDdr   := False
    dut.io.inStream.valid := True
    anyseq(dut.io.inStream.payload)
    dut.io.outStream.ready := True
    dut.io.axiMaster.ar.ready := False
    dut.io.axiMaster.r.valid  := False
    dut.io.axiMaster.r.payload.assignDontCare()
    dut.io.axiMaster.aw.ready := False
    dut.io.axiMaster.w.ready  := False
    dut.io.axiMaster.b.valid  := False
    dut.io.axiMaster.b.payload.assignDontCare()
  }
}

class FoldedConcatAxis0Formal extends Component {
  import FoldedConcatFormalSupport._
  // srcA: [0, 1), srcB: [1, 2), dst: [2, 4) -> 2 writes total (completes by cycle ~9)
  val desc = ConcatPassDesc(
    isChannelAxis = false,
    srcABaseWord = 0,
    srcBBaseWord = 1,
    dstBaseWord = 2,
    countA = 1,
    countB = 1,
    cChunksA = 1,
    chA = 1,
    chB = 1
  )
  val dut = FormalDut(new GemmFoldedEngine(I8(), I32(), makeConcatPlan(desc, outWords = 2), axiCfg))
  stubEngineIo(dut)
  assumeInitial(clockDomain.isResetActive)

  val aRdEn   = dut.aRdEn.pull()
  val aRdAddr = dut.aRdAddr.pull()
  val aWrEn   = dut.aWrEn.pull()
  val aWrAddr = dut.aWrAddr.pull()
  val aWrData = dut.aWrData.pull()
  val sramRd  = dut.sramARdRaw.pull()
  val pc      = dut.pc.pull()

  val seenConcat = RegInit(False)
  val writeCount = Reg(UInt(3 bits)) init (0)
  val prevRdEn   = RegNext(aRdEn, init = False)

  // Inside stateExecConcat, reads precede writes in a 2-cycle cadence after pc=0 decode
  when(dut.io.busy && pc === 0 && aWrEn && !dut.io.inStream.fire) {
    seenConcat := True
    writeCount := writeCount + 1
    assert(aWrAddr >= 2 && aWrAddr < 4, "Concat axis=0 write escaped [2, 4)")
    assert(prevRdEn, "Concat axis=0 write without preceding SRAM_A read")
    assert(aWrData.asBits === sramRd.asBits, "Concat axis=0 corrupted copied word")
  }
  when(dut.io.busy && pc === 0 && aRdEn) {
    assert(aRdAddr < 2, "Concat axis=0 read escaped [0, 2)")
  }
  assert(dut.io.axiMaster.aw.valid === False)
  assert(dut.io.axiMaster.w.valid === False)

  when(seenConcat && pc === 1) {
    assert(writeCount === 2, "Concat axis=0 exited with wrong write count")
  }
  cover(seenConcat && pc === 1 && writeCount === 2)
}

class FoldedConcatChannelFormal extends Component {
  import FoldedConcatFormalSupport._
  // srcA: 1 row x chA=3 (cChunksA=1 -> [0, 1)), srcB: 1 row x chB=2 (cChunksB=1 -> [1, 2))
  // out: 1 row x 5 elems -> 2 words -> dst: [2, 4), 2 writes total (completes by cycle ~14)
  val desc = ConcatPassDesc(
    isChannelAxis = true,
    srcABaseWord = 0,
    srcBBaseWord = 1,
    dstBaseWord = 2,
    countA = 1,
    countB = 1,
    cChunksA = 1,
    chA = 3,
    chB = 2
  )
  val dut = FormalDut(new GemmFoldedEngine(I8(), I32(), makeConcatPlan(desc, outWords = 2), axiCfg))
  stubEngineIo(dut)
  assumeInitial(clockDomain.isResetActive)

  val aRdEn   = dut.aRdEn.pull()
  val aRdAddr = dut.aRdAddr.pull()
  val aWrEn   = dut.aWrEn.pull()
  val aWrAddr = dut.aWrAddr.pull()
  val aWrData = dut.aWrData.pull()
  val pc      = dut.pc.pull()

  val seenConcat = RegInit(False)
  val writeCount = Reg(UInt(3 bits)) init (0)

  when(dut.io.busy && pc === 0 && aWrEn && !dut.io.inStream.fire) {
    seenConcat := True
    writeCount := writeCount + 1
    assert(aWrAddr >= 2 && aWrAddr < 4, "Concat axis=-1 write escaped [2, 4)")
    // 2nd write (writeCount == 1) is the end-of-row partial flush (5 % 4 == 1 valid lane)
    when(writeCount === 1) {
      assert(aWrData(1) === 0 && aWrData(2) === 0 && aWrData(3) === 0,
        "Concat axis=-1 partial row flush did not zero-pad trailing lanes")
    }
  }
  when(dut.io.busy && pc === 0 && aRdEn) {
    assert(aRdAddr < 2, "Concat axis=-1 read escaped [0, 2)")
  }
  assert(dut.io.axiMaster.aw.valid === False)
  assert(dut.io.axiMaster.w.valid === False)

  when(seenConcat && pc === 1) {
    assert(writeCount === 2, "Concat axis=-1 exited with wrong write count")
  }
  cover(seenConcat && pc === 1 && writeCount === 2)
}

object FoldedConcatFormal {
  def main(args: Array[String]): Unit = {
    val base = FormalConfig
      .withSymbiYosys
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
    base.withBMC(11).doVerify(new FoldedConcatAxis0Formal, "folded_concat_axis0_formal")
    base.withBMC(15).doVerify(new FoldedConcatChannelFormal, "folded_concat_channel_formal")
  }
}
