// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes.{I8, I32}
import spinalML.engine._

/**
 * Formal verification of [[GemmFoldedEngine]] `stateExecGlobalAvg`:
 * proves strict `SRAM_A` read/write bounds (no aliasing across src/acc/dst),
 * zero AXI4 writes, and exact write count on both partial-sum and final-output passes.
 */
object FoldedGlobalAvgFormalSupport {
  val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
  val engCfg = EngineConfig(
    mode = EngineMode.GemmFolded,
    macN = 1,
    macK = 4,
    vecLanes = 1,
    tileMax = (4, 4, 8),
    onChipSramBudgetBytes = 1024
  )

  def makePlan(desc: GlobalAvgPassDesc): FoldedPlan = {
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
      maxRowElems = 4,
      maxRows = 2,
      maxLogWindow = 4,
      addrCfg = AddrGen2DConfig(
        maxHIn = 2, maxWIn = 2, maxHOut = 1, maxWOut = 1,
        maxCChunks = 1, maxKernelH = 2, maxKernelW = 2,
        maxStrideH = 1, maxStrideW = 1, maxPadTop = 0, maxPadLeft = 0,
        maxMemDepth = 8
      ),
      postQuantCfg = PostQuantConfig(
        vecLanes = 1, macK = 4, accBits = 32, outElemBits = 8,
        multBits = 18, maxShiftBits = 6,
        enableBias = false, enableRequant = false, enableRelu = false,
        enableZeroPointOut = false, outFmts = Seq(QuantFmt.I8), rounding = engCfg.rounding
      ),
      vecCfg = VectorSfuCoreConfig(
        vecLanes = 1, maxRowElems = 4, maxRows = 2, maxLogWindow = 4,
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
      inputShape = Seq(1, 1, 4),
      inputBaseWord = 0,
      inputWords = 1,
      outputShape = Seq(1, 1, 4),
      outputBaseWord = desc.dstBaseWord,
      outputWords = 1,
      hwProfile = prof,
      passes = Seq(desc),
      totalBlobBytes = 0,
      totalSpillBytes = 0
    )
  }
}

class FoldedGlobalAvgPartialFormal extends Component {
  import FoldedGlobalAvgFormalSupport._
  // src: [0, 1), acc: [1, 5), dst: [5, 6) -> isFirst=true, isLast=false -> 4 acc writes
  val desc = GlobalAvgPassDesc(
    srcBaseWord = 0,
    accBaseWord = 1,
    dstBaseWord = 5,
    chunkPixels = 1,
    cChunks = 1,
    isFirst = true,
    isLast = false,
    avgShift = 1,
    avgMul = BigInt(0)
  )
  val dut = FormalDut(new GemmFoldedEngine(I8(), I32(), makePlan(desc), axiCfg))
  FoldedConcatFormalSupport.stubEngineIo(dut)
  assumeInitial(clockDomain.isResetActive)

  val aRdEn   = dut.aRdEn.pull()
  val aRdAddr = dut.aRdAddr.pull()
  val aWrEn   = dut.aWrEn.pull()
  val aWrAddr = dut.aWrAddr.pull()
  val pc      = dut.pc.pull()

  val seenGap    = RegInit(False)
  val writeCount = Reg(UInt(4 bits)) init (0)

  when(dut.io.busy && pc === 0 && aWrEn && !dut.io.inStream.fire) {
    seenGap    := True
    writeCount := writeCount + 1
    assert(aWrAddr >= 1 && aWrAddr < 5, "GlobalAvg partial write escaped acc [1, 5)")
  }
  when(dut.io.busy && pc === 0 && aRdEn) {
    assert(aRdAddr < 1, "GlobalAvg isFirst read escaped src [0, 1)")
  }
  assert(dut.io.axiMaster.aw.valid === False)
  assert(dut.io.axiMaster.w.valid === False)

  when(seenGap && pc === 1) {
    assert(writeCount === 4, "GlobalAvg partial pass exited with wrong acc write count")
  }
  cover(seenGap && pc === 1 && writeCount === 4)
}

class FoldedGlobalAvgFinalFormal extends Component {
  import FoldedGlobalAvgFormalSupport._
  // src: [0, 1), acc: [1, 5), dst: [5, 6) -> isFirst=false, isLast=true -> 1 packed dst write
  val desc = GlobalAvgPassDesc(
    srcBaseWord = 0,
    accBaseWord = 1,
    dstBaseWord = 5,
    chunkPixels = 1,
    cChunks = 1,
    isFirst = false,
    isLast = true,
    avgShift = 1,
    avgMul = BigInt(0)
  )
  val dut = FormalDut(new GemmFoldedEngine(I8(), I32(), makePlan(desc), axiCfg))
  FoldedConcatFormalSupport.stubEngineIo(dut)
  assumeInitial(clockDomain.isResetActive)

  val aRdEn   = dut.aRdEn.pull()
  val aRdAddr = dut.aRdAddr.pull()
  val aWrEn   = dut.aWrEn.pull()
  val aWrAddr = dut.aWrAddr.pull()
  val pc      = dut.pc.pull()

  val seenGap    = RegInit(False)
  val writeCount = Reg(UInt(4 bits)) init (0)

  when(dut.io.busy && pc === 0 && aWrEn && !dut.io.inStream.fire) {
    seenGap    := True
    writeCount := writeCount + 1
    assert(aWrAddr === 5, "GlobalAvg final write escaped dst [5, 6)")
  }
  when(dut.io.busy && pc === 0 && aRdEn) {
    assert(aRdAddr < 5, "GlobalAvg final read escaped src+acc [0, 5)")
  }
  assert(dut.io.axiMaster.aw.valid === False)
  assert(dut.io.axiMaster.w.valid === False)

  when(seenGap && pc === 1) {
    assert(writeCount === 1, "GlobalAvg final pass exited with wrong dst write count")
  }
  cover(seenGap && pc === 1 && writeCount === 1)
}

object FoldedGlobalAvgFormal {
  def main(args: Array[String]): Unit = {
    val base = FormalConfig
      .withSymbiYosys
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
    base.withBMC(22).doVerify(new FoldedGlobalAvgPartialFormal, "folded_global_avg_partial_formal")
    base.withBMC(26).doVerify(new FoldedGlobalAvgFinalFormal, "folded_global_avg_final_formal")
  }
}
