// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinal.lib.fsm._
import spinalML.dtypes.FloatML

/**
 * Hardware instruction bundle stored in the instruction ROM inside [[GemmFoldedEngine]].
 */
case class FoldedHwInstr(plan: FoldedPlan, axiAddrW: Int) extends Bundle {
  private val prof      = plan.hwProfile
  private val engineCfg = prof.engineCfg
  private val addrCfg   = prof.addrCfg
  private val sramAddrW  = log2Up(prof.sramAWords max 2)
  private val inputBytes = if (plan.inputInDdr) plan.inputWords * ((engineCfg.macK * prof.elemBits) / 8) else 0
  private val ddrOffW    = log2Up((plan.totalBlobBytes max plan.totalSpillBytes max inputBytes max 64) + 1)
  private val (mTotW, nTotW, totalChunksW, kTilesW) = FoldedInstrCodec.gemmLoopWidths(plan)

  val opcode           = UInt(4 bits)
  val bank             = UInt(1 bit)
  val needLoadW        = Bool()
  val wIs4Bit          = Bool()
  val wDdrOffset       = UInt(ddrOffW bits)

  // GEMM layer loop bounds & AddrGen2D fields (tiles generated in hardware)
  val mTot             = UInt(mTotW bits)
  val nTot             = UInt(nTotW bits)
  val totalChunks      = UInt(totalChunksW bits)
  val kTiles           = UInt(kTilesW bits)
  val curLastMask      = Bits(engineCfg.macK bits)
  val isLinear         = Bool()
  val aBaseWord        = UInt(sramAddrW bits)
  val hIn              = UInt(addrCfg.hInW bits)
  val wIn              = UInt(addrCfg.wInW bits)
  val wOut             = UInt(addrCfg.wOutW bits)
  val cChunks          = UInt(addrCfg.cChunkW bits)
  val wordsPerRow      = UInt(addrCfg.rowWordsW bits)
  val kH               = UInt(addrCfg.kHW bits)
  val kW               = UInt(addrCfg.kWW bits)
  val strideH          = UInt(addrCfg.strideHW bits)
  val strideW          = UInt(addrCfg.strideWW bits)
  val padTop           = UInt(addrCfg.padTW bits)
  val padLeft          = UInt(addrCfg.padLW bits)

  // Output / writeback geometry
  val dstBaseWord      = UInt(sramAddrW bits)
  val dstRowStride     = UInt(sramAddrW bits)
  val biasEn           = Bool()
  val requantEn        = Bool()
  val shift            = UInt(6 bits)
  val reluEn           = Bool()
  val zpOut            = SInt(prof.elemBits + 2 bits)

  // VPU / Pool2D / Compact / Spill fields
  val srcBBaseWord     = UInt(sramAddrW bits)
  val totalWords       = UInt(sramAddrW + 1 bits)
  val vpuSubOp         = UInt(4 bits) // Alu opId, Sfu funcId, or isAvg(0)
  val vpuRows          = UInt(prof.vecCfg.rowsW bits)
  val vpuRowElems      = UInt(prof.vecCfg.rowElemsW bits)
  val curCols          = UInt(log2Up(((addrCfg.maxCChunks * engineCfg.macK) max engineCfg.maxTileN max engineCfg.macK) + 1) bits)
  val hOut             = UInt(addrCfg.hOutW bits)
  val poolStride       = UInt(addrCfg.strideHW bits)
  val paramBeats       = UInt(prof.vecCfg.rowBeatsW bits)
  val avgMul           = UInt(prof.vecCfg.reduceCfg.avgMulW bits)
}

/**
 * Shared 4 KiB-bounded AXI4 burst-length helper for [[FoldedAxiReader]] and [[FoldedAxiWriter]].
 */
private[engine] object FoldedAxiBurst {
  case class BurstPlan(beatsToBoundary: UInt, burstLen: UInt)

  def plan(addrReg: UInt, remaining: UInt, bytesPerBeat: Int, maxBurstBeats: Int): BurstPlan = {
    val offsetInPage    = addrReg(0, 12 bits)
    val bytesToBoundary = U(4096, 13 bits) - offsetInPage.resize(13 bits)
    val beatsToBoundary = (bytesToBoundary >> log2Up(bytesPerBeat)).resize(16 bits)
    val burstLen        = remaining.min(U(maxBurstBeats, 17 bits)).min(beatsToBoundary.max(1).resize(17 bits))
    BurstPlan(beatsToBoundary, burstLen)
  }
}

/**
 * Reusable AXI4 read-burst streamer (`address, axiBeats -> Stream[Bits(axiDataWidth)]`).
 * Splits transfers at `maxBurstBeats` (256) and 4 KiB page boundaries.
 * Pre-registers AR outputs one cycle before issue so `ar.len`/`burstRemain` stay off the timing path.
 */
case class FoldedAxiReader(axiConfig: Axi4Config, maxBurstBeats: Int = 256) extends Component {
  val bytesPerBeat = axiConfig.dataWidth / 8

  val io = new Bundle {
    val cmd  = slave(Stream(new Bundle {
      val addr  = UInt(axiConfig.addressWidth bits)
      val beats = UInt(17 bits)
    }))
    val axi  = master(Axi4ReadOnly(axiConfig))
    val data = master(Stream(Bits(axiConfig.dataWidth bits)))
  }

  val remaining   = Reg(UInt(17 bits)) init (0)
  val burstRemain = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)
  val addrReg     = Reg(UInt(axiConfig.addressWidth bits)) init (0)

  val arValidReg   = RegInit(False)
  val arAddrReg    = Reg(UInt(axiConfig.addressWidth bits)) init (0)
  val arLenReg     = Reg(UInt(8 bits)) init (0)
  val arBeatsReg   = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)
  val planValidReg = RegInit(False)
  val planBeatsReg = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)
  val cmdReadyReg  = RegInit(True)

  // Equivalent to (remaining === 0) && (burstRemain === 0) && !arValidReg, pre-registered for timing
  io.cmd.ready := cmdReadyReg
  when(io.cmd.fire) {
    addrReg     := io.cmd.addr
    remaining   := io.cmd.beats
    cmdReadyReg := (io.cmd.beats === 0)
  } elsewhen(!arValidReg && (remaining === 0) && (burstRemain === 1) && io.axi.r.fire) {
    cmdReadyReg := True
  }

  val burstPlan       = FoldedAxiBurst.plan(addrReg, remaining, bytesPerBeat, maxBurstBeats)
  val beatsToBoundary = burstPlan.beatsToBoundary
  val burstLen        = burstPlan.burstLen

  io.axi.ar.valid := arValidReg
  io.axi.ar.addr  := arAddrReg
  io.axi.ar.len   := arLenReg
  io.axi.ar.size  := log2Up(bytesPerBeat)
  io.axi.ar.burst := B"01"
  io.axi.ar.id    := 0
  if (io.axi.ar.config.useProt)  io.axi.ar.prot  := 0
  if (io.axi.ar.config.useCache) io.axi.ar.cache := 0
  if (io.axi.ar.config.useLock)  io.axi.ar.lock  := 0
  if (io.axi.ar.config.useQos)    io.axi.ar.qos    := 0
  if (io.axi.ar.config.useRegion) io.axi.ar.region := 0

  // Two-stage burst issue: Stage A registers burstLen, Stage B issues AR + updates addrReg/remaining
  when(!planValidReg && !arValidReg && (remaining =/= 0) && (burstRemain === 0)) {
    planValidReg := True
    planBeatsReg := burstLen.resized
  }
  when(planValidReg) {
    planValidReg := False
    arValidReg   := True
    arAddrReg    := addrReg
    arLenReg     := (planBeatsReg - 1).resize(8 bits)
    arBeatsReg   := planBeatsReg
    addrReg      := addrReg + (planBeatsReg << log2Up(bytesPerBeat)).resize(axiConfig.addressWidth)
    remaining    := remaining - planBeatsReg.resize(17 bits)
  }

  when(io.axi.ar.fire) {
    arValidReg  := False
    burstRemain := arBeatsReg
  }

  io.data.valid := io.axi.r.valid
  io.data.payload := io.axi.r.data
  io.axi.r.ready := io.data.ready
  when(io.axi.r.fire && burstRemain =/= 0) {
    burstRemain := burstRemain - 1
  }
}

/**
 * Reusable AXI4 write-burst streamer (`address, axiBeats` + `Stream[Bits(axiDataWidth)]`).
 * Splits transfers at `maxBurstBeats` (256) and 4 KiB page boundaries.
 * Pre-registers AW outputs one cycle before issue so `aw.len`/`burstRemain` stay off the timing path.
 */
case class FoldedAxiWriter(axiConfig: Axi4Config, maxBurstBeats: Int = 256) extends Component {
  val bytesPerBeat = axiConfig.dataWidth / 8

  val io = new Bundle {
    val cmd  = slave(Stream(new Bundle {
      val addr  = UInt(axiConfig.addressWidth bits)
      val beats = UInt(17 bits)
    }))
    val data = slave(Stream(Bits(axiConfig.dataWidth bits)))
    val strb = in(Bits(bytesPerBeat bits))
    val axi  = master(Axi4WriteOnly(axiConfig))
    val busy = spinal.core.out(Bool())
  }

  val remaining   = Reg(UInt(17 bits)) init (0)
  val burstRemain = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)
  val bPending    = RegInit(False)
  val addrReg     = Reg(UInt(axiConfig.addressWidth bits)) init (0)

  val awValidReg   = RegInit(False)
  val awAddrReg    = Reg(UInt(axiConfig.addressWidth bits)) init (0)
  val awLenReg     = Reg(UInt(8 bits)) init (0)
  val awBeatsReg   = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)
  val planValidReg = RegInit(False)
  val planBeatsReg = Reg(UInt(log2Up(maxBurstBeats + 1) bits)) init (0)

  val isIdle   = (remaining === 0) && (burstRemain === 0) && !bPending && !awValidReg && !planValidReg
  io.busy     := !isIdle
  io.cmd.ready := isIdle

  when(io.cmd.fire) {
    addrReg   := io.cmd.addr
    remaining := io.cmd.beats
  }

  val burstPlan       = FoldedAxiBurst.plan(addrReg, remaining, bytesPerBeat, maxBurstBeats)
  val beatsToBoundary = burstPlan.beatsToBoundary
  val burstLen        = burstPlan.burstLen

  io.axi.aw.valid := awValidReg
  io.axi.aw.addr  := awAddrReg
  io.axi.aw.len   := awLenReg
  io.axi.aw.size  := log2Up(bytesPerBeat)
  io.axi.aw.burst := B"01"
  io.axi.aw.id    := 0
  if (io.axi.aw.config.useProt)  io.axi.aw.prot  := 0
  if (io.axi.aw.config.useCache) io.axi.aw.cache := 0
  if (io.axi.aw.config.useLock)  io.axi.aw.lock  := 0
  if (io.axi.aw.config.useQos)    io.axi.aw.qos    := 0
  if (io.axi.aw.config.useRegion) io.axi.aw.region := 0

  // Two-stage burst issue: Stage A registers burstLen, Stage B issues AW + updates addrReg/remaining
  when(!planValidReg && !awValidReg && (remaining =/= 0) && (burstRemain === 0) && !bPending) {
    planValidReg := True
    planBeatsReg := burstLen.resized
  }
  when(planValidReg) {
    planValidReg := False
    awValidReg   := True
    awAddrReg    := addrReg
    awLenReg     := (planBeatsReg - 1).resize(8 bits)
    awBeatsReg   := planBeatsReg
    addrReg      := addrReg + (planBeatsReg << log2Up(bytesPerBeat)).resize(axiConfig.addressWidth)
    remaining    := remaining - planBeatsReg.resize(17 bits)
  }

  when(io.axi.aw.fire) {
    awValidReg  := False
    burstRemain := awBeatsReg
    bPending    := True
  }

  io.axi.w.valid   := io.data.valid && (burstRemain =/= 0)
  io.axi.w.data    := io.data.payload
  io.axi.w.strb    := io.strb
  io.axi.w.last    := burstRemain === 1
  io.data.ready    := io.axi.w.ready && (burstRemain =/= 0)

  when(io.axi.w.fire) {
    burstRemain := burstRemain - 1
  }

  io.axi.b.ready := bPending
  when(io.axi.b.fire) {
    bPending := False
  }
}

/**
 * Complete bounded-area folded inference engine executing a compiled [[FoldedPlan]].
 *
 * Instantiates ONE `GemmEngine`, ONE `AddrGen2D`, ONE `PostQuant` (+ word packer),
 * ONE optional `VectorSfuCore` (pruned when `needVpu == false`), ONE single-port/simple-dual-port
 * `SRAM_A` BSRAM for hot activations, ONE Ping-Pong `SRAM_W` (`2` banks) with AXI4 DMA,
 * and a descriptor sequencer with strict inter-pass memory barriers.
 */
case class GemmFoldedEngine[T <: Data, TAcc <: Data](
  dataType: HardType[T],
  accType: HardType[TAcc],
  plan: FoldedPlan,
  axiConfig: Axi4Config
) extends Component {

  private val prof      = plan.hwProfile
  private val cfg       = prof.engineCfg
  private val gemmCfg   = cfg.toGemmConfig()
  private val macN      = cfg.macN
  private val macK      = cfg.macK
  private val vecLanes  = cfg.vecLanes
  private val elemBits  = prof.elemBits
  private val wBits     = prof.wStorageBits
  private val sramAddrW = log2Up(prof.sramAWords max 2)
  private val wDepth    = (cfg.maxNGrps * cfg.maxChunksK) max 2
  private val wAddrW    = log2Up(wDepth)
  private val axiDataW  = axiConfig.dataWidth
  private val axiBytes  = axiDataW / 8
  private val aWordBits = macK * elemBits
  private val wWordBits = macN * macK * wBits
  private val aSubW     = log2Up((macK / vecLanes) max 2)
  private val nPasses   = plan.passes.length max 1
  private val pcW       = log2Up(nPasses + 1)

  require(axiDataW >= 32 && isPow2(axiDataW), "axiConfig.dataWidth must be a power of 2 >= 32")
  require(aWordBits % 32 == 0 || axiDataW == 32, s"aWordBits=$aWordBits must be 32-bit aligned")
  require(wWordBits % 32 == 0, s"wWordBits=$wWordBits must be 32-bit aligned")

  val io = new Bundle {
    val start         = spinal.core.in(Bool())
    val inputDdrAddr  = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val weightDdrAddr = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val outputDdrAddr = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val spillDdrAddr  = spinal.core.in(UInt(axiConfig.addressWidth bits)) default (U(0, axiConfig.addressWidth bits))
    val writeToDdr    = spinal.core.in(Bool())
    val loadFromDdr   = spinal.core.in(Bool())
    val inStream      = slave(Stream(Vec(Bits(elemBits bits), macK)))
    val outStream     = master(Stream(Vec(Bits(elemBits bits), macK)))
    val axiMaster     = master(Axi4(axiConfig))
    val busy          = spinal.core.out(Bool())
    val done          = spinal.core.out(Bool())
  }

  // ===========================================================================
  // 1. Instruction ROM built from FoldedPlan.passes (pure-Scala pack -> Mem.readSync BSRAM)
  // ===========================================================================
  val instrReg = Reg(FoldedHwInstr(plan, axiConfig.addressWidth))
  private val instrLayout = FoldedInstrCodec.layout(plan)
  private val instrBits   = FoldedInstrCodec.totalBits(plan)
  require(
    instrReg.getBitsWidth == instrBits,
    s"FoldedInstrCodec bit-width mismatch: codec=$instrBits vs FoldedHwInstr=${instrReg.getBitsWidth}"
  )

  val instrRom = if (!plan.streamInstrFromDdr) {
    val initContent: Seq[Bits] =
      if (plan.passes.nonEmpty) plan.passes.map(p => B(FoldedInstrCodec.encodePass(p, plan, instrLayout), instrBits bits))
      else Seq(B(0, instrBits bits))
    Mem(Bits(instrBits bits), initialContent = initContent)
  } else null
  val instrRomAddr = if (!plan.streamInstrFromDdr) UInt(log2Up(nPasses max 2) bits) else null
  val instrRomEn   = if (!plan.streamInstrFromDdr) Bool() else null
  if (!plan.streamInstrFromDdr) instrRomEn := False
  val instrRomData = if (!plan.streamInstrFromDdr) instrRom.readSync(instrRomAddr, enable = instrRomEn) else null
  private val instrStride = if (plan.streamInstrFromDdr) plan.instrStrideBytes else 0
  private val instrBeats  = if (plan.streamInstrFromDdr) (instrStride / axiBytes) else 0
  private val instr32s    = if (plan.streamInstrFromDdr) (instrStride / 4) else 0
  val instrFetchBuf = if (plan.streamInstrFromDdr) Reg(Bits(instrBits bits)) init (0) else null

  // ===========================================================================
  // 2. Shared BSRAM Memories (SRAM_A + Ping-Pong SRAM_W0/W1 + Bias/Scale tables)
  // ===========================================================================
  val sramA = Mem(Vec(Bits(elemBits bits), macK), prof.sramAWords)
  val sramW0 = Mem(Vec(Vec(Bits(wBits bits), macK), macN), wDepth)
  val sramW1 = Mem(Vec(Vec(Bits(wBits bits), macK), macN), wDepth)
  val useBramBiasMul = plan.useBramBiasMul && (vecLanes == 1)
  private val bmEntryW = log2Up(prof.maxBiasEntries max 2)
  private val bmAddrW  = bmEntryW + 1
  val biasMulMem = if (useBramBiasMul) {
    val m = Mem(Bits(64 bits), prof.maxBiasEntries * 2)
    m.addAttribute("ram_style", "block")
    m
  } else null
  val biasMem0 = if (!useBramBiasMul) Mem(Bits(32 bits), prof.maxBiasEntries) else null
  val mulMem0  = if (!useBramBiasMul) Mem(Bits(32 bits), prof.maxBiasEntries) else null
  val biasMem1 = if (!useBramBiasMul) Mem(Bits(32 bits), prof.maxBiasEntries) else null
  val mulMem1  = if (!useBramBiasMul) Mem(Bits(32 bits), prof.maxBiasEntries) else null

  // Single read & write port muxes on SRAM_A (GEMM phase 3 uses a dedicated 1-FF 2:1 mux for timing)
  val aRdEn          = Bool()
  val aRdAddr        = UInt(sramAddrW bits)
  val aRdEnNonGemm   = Bool()
  val aRdAddrNonGemm = UInt(sramAddrW bits)
  val gemmSramRdReg  = RegInit(False)
  val aWrEn          = Bool()
  val aWrAddr        = UInt(sramAddrW bits)
  val aWrData        = Vec(Bits(elemBits bits), macK)
  aRdEnNonGemm := False; aRdAddrNonGemm := 0
  aWrEn        := False; aWrAddr := 0; aWrData := Vec(B(0, elemBits bits), macK)

  val sramARdRaw = sramA.readSync(aRdAddr, enable = aRdEn)
  when(aWrEn) { sramA.write(aWrAddr, aWrData) }

  // ===========================================================================
  // 3. Core Compute Engines (Gemm + AddrGen2D + PostQuant + Packer + VPU)
  // ===========================================================================
  val gemm    = GemmEngine(dataType, accType, gemmCfg)
  val addrGen = AddrGen2D(dataType, gemmCfg, prof.addrCfg)
  val packer  = PostQuantWordPacker(macK, vecLanes, elemBits, maxCols = (prof.sramAWords * macK) max cfg.maxTileN max 4096)

  val activeBank = RegInit(False) // 0: sramW0, 1: sramW1
  val activeWIs4 = RegInit(False)

  // GemmEngine <-> AddrGen2D <-> SRAM_A
  aRdEn   := Mux(gemmSramRdReg, addrGen.io.memEn, aRdEnNonGemm)
  aRdAddr := Mux(gemmSramRdReg, addrGen.io.memAddr, aRdAddrNonGemm)
  addrGen.io.cmdStart := False
  addrGen.io.aPort    <> gemm.io.aPort
  for (k <- 0 until macK) {
    addrGen.io.memData(k).assignFromBits(sramARdRaw(k))
  }

  // GemmEngine <-> Ping-Pong SRAM_W0 / SRAM_W1 (+ W4 sign-extension if mixed/W4)
  val w0RdRaw = sramW0.readSync(gemm.io.wPort.addr, enable = gemm.io.wPort.valid && !activeBank)
  val w1RdRaw = sramW1.readSync(gemm.io.wPort.addr, enable = gemm.io.wPort.valid && activeBank)
  val activeBankDelayed = RegNextWhen(activeBank, gemm.io.wPort.valid, init = False)
  for (n <- 0 until macN; k <- 0 until macK) {
    val rawBits = Mux(activeBankDelayed, w1RdRaw(n)(k), w0RdRaw(n)(k))
    if (prof.isFloat) {
      gemm.io.wPort.data(n)(k).assignFromBits(rawBits)
    } else if (wBits == 4) {
      gemm.io.wPort.data(n)(k).assignFromBits(rawBits.asSInt.resize(elemBits).asBits)
    } else if (prof.needW4) {
      val s4 = rawBits(3 downto 0).asSInt.resize(elemBits).asBits
      val s8 = rawBits.resize(elemBits)
      gemm.io.wPort.data(n)(k).assignFromBits(Mux(activeWIs4, s4, s8))
    } else {
      gemm.io.wPort.data(n)(k).assignFromBits(rawBits)
    }
  }

  // Per-channel bias & scale lookup synchronized with gemm.io.out beats
  val pqColW = log2Up(cfg.maxTileN + 1)
  val pqCol  = Reg(UInt(pqColW bits)) init (0)
  val pqNextColComb = UInt(pqColW bits)
  val pqNc = (pqCol +^ U(vecLanes)).resize(pqColW + 1)
  pqNextColComb := Mux(pqNc >= packer.io.curCols.resize(pqColW + 1), U(0, pqColW bits), pqNc.resize(pqColW))
  when(gemm.io.cmd.fire) { pqCol := 0 }
  when(gemm.io.out.fire) { pqCol := pqNextColComb }

  val tileBank = RegInit(False)
  val bmRdData = if (useBramBiasMul) {
    val bmRdBank = Mux(gemm.io.cmd.fire, tileBank, activeBank)
    val bmRdCol  = Mux(gemm.io.cmd.fire, U(0, bmEntryW bits), pqNextColComb.resize(bmEntryW))
    val bmRdAddr = (bmRdBank.asUInt ## bmRdCol).asUInt.resize(bmAddrW)
    biasMulMem.readSync(bmRdAddr, enable = gemm.io.cmd.fire || gemm.io.out.fire)
  } else null

  val postQuantOut = Stream(Vec(Bits(elemBits bits), vecLanes))

  // Connect PostQuant (integer) or PostQuantFloat (FloatML)
  // Remove duplicate instrReg declaration (moved above for readSync width check)
  if (!prof.isFloat) {
    val pq        = PostQuant(prof.postQuantCfg)
    val shiftBits = prof.postQuantCfg.maxShiftBits
    val mulShift  = 32 - shiftBits
    require(prof.postQuantCfg.multBits <= mulShift,
      s"PostQuantConfig multBits=${prof.postQuantCfg.multBits} exceeds packed mul32 payload ($mulShift bits)")

    pq.io.params.outFmtId := 0
    if (prof.postQuantCfg.enableBias)         pq.io.params.biasEn    := instrReg.biasEn
    if (prof.postQuantCfg.enableRequant)      pq.io.params.requantEn := instrReg.requantEn
    if (prof.postQuantCfg.enableRelu)         pq.io.params.reluEn    := instrReg.reluEn
    if (prof.postQuantCfg.enableZeroPointOut) pq.io.params.zpOut     := instrReg.zpOut

    for (l <- 0 until vecLanes) {
      val (bRaw, mRaw) = if (useBramBiasMul) {
        (bmRdData(63 downto 32), bmRdData(31 downto 0))
      } else {
        val ch = (pqCol +^ U(l)).resize(bmEntryW)
        (Mux(activeBank, biasMem1.readAsync(ch), biasMem0.readAsync(ch)),
         Mux(activeBank, mulMem1.readAsync(ch), mulMem0.readAsync(ch)))
      }
      if (l == 0) pq.io.params.shift := mRaw(mulShift, shiftBits bits).asUInt
      if (prof.postQuantCfg.enableBias)    pq.io.bias(l)     := bRaw.asSInt.resized
      if (prof.postQuantCfg.enableRequant) pq.io.scaleMul(l) := mRaw(0, prof.postQuantCfg.multBits bits).asUInt
      pq.io.in.payload(l) := gemm.io.out.payload(l).asBits.asSInt
    }
    pq.io.in.valid := gemm.io.out.valid
    gemm.io.out.ready := pq.io.in.ready
    postQuantOut << pq.io.out
  } else {
    val pqf = PostQuantFloat(vecLanes, prof.expBits, prof.mantBits,
      enableBias = prof.postQuantCfg.enableBias, enableScale = false, enableRelu = prof.postQuantCfg.enableRelu)
    if (prof.postQuantCfg.enableBias) pqf.io.biasEn := instrReg.biasEn
    if (prof.postQuantCfg.enableRelu) pqf.io.reluEn := instrReg.reluEn
    for (l <- 0 until vecLanes) {
      val bRaw = if (useBramBiasMul) {
        bmRdData(63 downto 32)
      } else {
        val ch = (pqCol +^ U(l)).resize(bmEntryW)
        Mux(activeBank, biasMem1.readAsync(ch), biasMem0.readAsync(ch))
      }
      if (prof.postQuantCfg.enableBias) pqf.io.bias(l).assignFromBits(bRaw(elemBits - 1 downto 0))
      pqf.io.in.payload(l).assignFromBits(gemm.io.out.payload(l).asBits)
    }
    pqf.io.in.valid := gemm.io.out.valid
    gemm.io.out.ready := pqf.io.in.ready
    postQuantOut.arbitrationFrom(pqf.io.out)
    for (l <- 0 until vecLanes) {
      postQuantOut.payload(l) := pqf.io.out.payload(l).asBits
    }
  }

  // Shared PostQuantWordPacker (feeds SRAM_A either from PostQuant or COMPACT_FLAT)
  val packerInMux = Stream(Vec(Bits(elemBits bits), vecLanes))
  packer.io.in << packerInMux

  // Optional unified VectorSfuCore
  val vpuOpt: Option[VectorSfuCore[T]] = if (prof.needVpu) Some(VectorSfuCore(dataType, prof.vecCfg)) else None
  vpuOpt.foreach { v =>
    v.io.cmd.valid    := False; v.io.cmd.payload.assignDontCare()
    v.io.inX.valid    := False; v.io.inX.payload.assignDontCare()
    v.io.inAuxA.valid := False; v.io.inAuxA.payload.assignDontCare()
    v.io.inAuxB.valid := False; v.io.inAuxB.payload.assignDontCare()
    v.io.paramWrEn    := False; v.io.paramAddr := 0
    v.io.gammaIn.foreach(_.assignFromBits(B(0, elemBits bits)))
    v.io.betaIn.foreach(_.assignFromBits(B(0, elemBits bits)))
    v.io.out.ready    := False
  }

  // ===========================================================================
  // 4. Unified AXI4 Read & Write DMA Engines
  // ===========================================================================
  val axiReader = FoldedAxiReader(axiConfig)
  val axiWriter = FoldedAxiWriter(axiConfig)
  io.axiMaster.ar << axiReader.io.axi.ar
  axiReader.io.axi.r << io.axiMaster.r
  io.axiMaster.aw << axiWriter.io.axi.aw
  io.axiMaster.w  << axiWriter.io.axi.w
  axiWriter.io.axi.b << io.axiMaster.b

  axiReader.io.cmd.valid := False; axiReader.io.cmd.payload.assignDontCare()
  axiWriter.io.cmd.valid := False; axiWriter.io.cmd.payload.assignDontCare()
  axiWriter.io.data.valid := False; axiWriter.io.data.payload := 0
  axiWriter.io.strb := B((1 << axiBytes) - 1, axiBytes bits)

  // Sub-beat serializer for reading 32-bit chunks from axiReader.io.data (works identically for 32b and 128b AXI)
  val axiChunksPerBeat = axiDataW / 32
  val rBeatBuf   = Reg(Bits(axiDataW bits)) init (0)
  val rChunkIdx  = Reg(UInt(log2Up(axiChunksPerBeat max 2) bits)) init (0)
  val rBufValid  = RegInit(False)
  val read32Stream = Stream(Bits(32 bits))

  axiReader.io.data.ready := !rBufValid
  when(axiReader.io.data.fire) {
    rBeatBuf  := axiReader.io.data.payload
    rChunkIdx := 0
    rBufValid := True
  }
  read32Stream.valid := rBufValid
  read32Stream.payload := (if (axiChunksPerBeat == 1) rBeatBuf(31 downto 0) else rBeatBuf.subdivideIn(32 bits)(rChunkIdx))
  when(read32Stream.fire) {
    if (axiChunksPerBeat == 1) {
      rBufValid := False
    } else {
      when(rChunkIdx === U(axiChunksPerBeat - 1)) {
        rBufValid := False
        rChunkIdx := 0
      } otherwise {
        rChunkIdx := rChunkIdx + 1
      }
    }
  }
  read32Stream.ready := False

  // ===========================================================================
  // 5. Master Sequencer & Ping-Pong W Loader
  // ===========================================================================
  val pc          = Reg(UInt(pcW bits)) init (0)
  if (!plan.streamInstrFromDdr) instrRomAddr := pc.resized
  val wLoadedMask = Vec(RegInit(False), 2)
  val wBankOffset = Vec(Reg(UInt(log2Up((plan.totalBlobBytes max 64) + 1) bits)) init (0), 2)
  val dmaWActive  = RegInit(False)
  val dmaWBank    = RegInit(False)
  val dmaWTargetW = Reg(UInt(wAddrW + 1 bits)) init (0)
  val dmaWNCols   = Reg(UInt(log2Up(cfg.maxTileN + 1) bits)) init (0)
  val dmaWIs4Bit  = RegInit(False)

  // Pack incoming 32-bit AXI chunks into W words (`macN * macK * wBits`), then `curN` pairs of (bias32, scale32)
  val w32PerWord  = wWordBits / 32
  val wWordBuf    = Vec(Reg(Bits(32 bits)) init (0), w32PerWord)
  val wSub32Cnt   = Reg(UInt(log2Up(w32PerWord max 2) bits)) init (0)
  val wWordCnt    = Reg(UInt(wAddrW + 1 bits)) init (0)
  val bsSubCnt    = RegInit(False) // False: bias32, True: mul32
  val bsIdxCnt    = Reg(UInt(log2Up(cfg.maxTileN + 1) bits)) init (0)
  val bsTempBias  = Reg(Bits(32 bits)) init (0)
  val dmaWPhase   = Reg(UInt(2 bits)) init (0) // 0: idle, 1: weights, 2: padding-drain, 3: bias+scale

  // Helper: write assembled W word (handling optional 4b->8b expansion if mixed model)
  val wAssembled = Bits(wWordBits bits)
  for (i <- 0 until w32PerWord) wAssembled(i * 32, 32 bits) := wWordBuf(i)

  // Pre-clear weight DMA counters while idle so axiReader.io.cmd.fire need not drive biasMem0 indices
  when(!dmaWActive) {
    wSub32Cnt := 0
    wWordCnt  := 0
    bsSubCnt  := False
    bsIdxCnt  := 0
  } elsewhen(dmaWPhase === 1) {
    read32Stream.ready := True
    when(read32Stream.fire) {
      val nextBuf = Vec(Bits(32 bits), w32PerWord)
      for (i <- 0 until w32PerWord) nextBuf(i) := wWordBuf(i)
      nextBuf(wSub32Cnt.resized) := read32Stream.payload

      val nextSub = wSub32Cnt + 1
      if (w32PerWord == 1) {
        wSub32Cnt := 0
        val wVec = Vec(Vec(Bits(wBits bits), macK), macN)
        for (n <- 0 until macN; k <- 0 until macK) {
          wVec(n)(k) := nextBuf(0)((n * macK + k) * wBits, wBits bits)
        }
        when(!dmaWBank) { sramW0.write(wWordCnt.resized, wVec) } otherwise { sramW1.write(wWordCnt.resized, wVec) }
        val nextWC = wWordCnt + 1
        wWordCnt := nextWC
        when(nextWC === dmaWTargetW) {
          val beatAligned = !rBufValid || (if (axiChunksPerBeat == 1) True else (rChunkIdx === U(axiChunksPerBeat - 1)))
          dmaWPhase := Mux(beatAligned, U(3, 2 bits), U(2, 2 bits))
        }
      } else {
        wWordBuf := nextBuf
        when(wSub32Cnt === U(w32PerWord - 1)) {
          wSub32Cnt := 0
          val fullBits = Bits(wWordBits bits)
          for (i <- 0 until w32PerWord) fullBits(i * 32, 32 bits) := nextBuf(i)
          val wVec = Vec(Vec(Bits(wBits bits), macK), macN)
          for (n <- 0 until macN; k <- 0 until macK) {
            wVec(n)(k) := fullBits((n * macK + k) * wBits, wBits bits)
          }
          when(!dmaWBank) { sramW0.write(wWordCnt.resized, wVec) } otherwise { sramW1.write(wWordCnt.resized, wVec) }
          val nextWC = wWordCnt + 1
          wWordCnt := nextWC
          when(nextWC === dmaWTargetW) {
            // Skip any remaining 32-bit padding chunks in the current AXI beat before reading bias/scale
            val beatAligned = !rBufValid || (if (axiChunksPerBeat == 1) True else (rChunkIdx === U(axiChunksPerBeat - 1)))
            dmaWPhase := Mux(beatAligned, U(3, 2 bits), U(2, 2 bits))
          }
        } otherwise {
          wSub32Cnt := nextSub.resized
        }
      }
    }
  } elsewhen(dmaWPhase === 2) {
    // Drain trailing padding chunks of last weight AXI beat
    read32Stream.ready := True
    when(!rBufValid) {
      dmaWPhase := 3
    } elsewhen(read32Stream.fire && (if (axiChunksPerBeat == 1) True else (rChunkIdx === U(axiChunksPerBeat - 1)))) {
      dmaWPhase := 3
    }
  } elsewhen(dmaWPhase === 3) {
    read32Stream.ready := True
    when(read32Stream.fire) {
      when(!bsSubCnt) {
        bsTempBias := read32Stream.payload
        bsSubCnt   := True
      } otherwise {
        bsSubCnt := False
        val mulVal = read32Stream.payload
        if (useBramBiasMul) {
          val bmWrAddr = (dmaWBank.asUInt ## bsIdxCnt.resize(bmEntryW)).asUInt.resize(bmAddrW)
          biasMulMem.write(bmWrAddr, bsTempBias ## mulVal)
        } else {
          when(!dmaWBank) {
            biasMem0.write(bsIdxCnt.resized, bsTempBias)
            mulMem0.write(bsIdxCnt.resized, mulVal)
          } otherwise {
            biasMem1.write(bsIdxCnt.resized, bsTempBias)
            mulMem1.write(bsIdxCnt.resized, mulVal)
          }
        }
        val nextBs = bsIdxCnt + 1
        bsIdxCnt := nextBs
        when(nextBs === dmaWNCols) {
          dmaWPhase  := 0
          dmaWActive := False
        }
      }
    }
  }

  // Defaults for shared components
  gemm.io.cmd.valid           := False; gemm.io.cmd.payload.assignDontCare()
  addrGen.io.cmd.assignDontCare()
  packer.io.curCols           := 1
  packer.io.wordOut.ready     := False
  packerInMux.valid           := False
  packerInMux.payload         := Vec(B(0, elemBits bits), vecLanes)
  postQuantOut.ready          := False
  io.inStream.ready           := False
  io.outStream.valid          := False
  io.outStream.payload        := Vec(B(0, elemBits bits), macK)

  val busyReg = Bool()
  busyReg := True
  io.busy := busyReg
  val donePulse = RegInit(False)
  donePulse := False
  io.done := donePulse

  // Sub-FSM tracking registers
  val cntA     = Reg(UInt(sramAddrW + 2 bits)) init (0)
  val cntB     = Reg(UInt(sramAddrW + 2 bits)) init (0)
  val subCnt   = Reg(UInt(aSubW bits)) init (0)
  val wordBuf  = Vec(Reg(Bits(elemBits bits)) init (0), macK)
  val auxBuf   = Vec(Reg(Bits(elemBits bits)) init (0), macK)
  val wbAddr   = Reg(UInt(sramAddrW bits)) init (0)
  val wbRow    = Reg(UInt(sramAddrW bits)) init (0)
  val wordsLeft = Reg(UInt(sramAddrW + 2 bits)) init (0)
  val gemmDoneFlag = RegInit(False)
  val packDoneFlag = RegInit(False)
  val poolY    = Reg(UInt(prof.addrCfg.hOutW bits)) init (0)
  val poolX    = Reg(UInt(prof.addrCfg.wOutW bits)) init (0)
  val poolCC   = Reg(UInt(prof.addrCfg.cChunkW bits)) init (0)
  val poolKy   = Reg(UInt(prof.addrCfg.kHW bits)) init (0)
  val poolKx   = Reg(UInt(prof.addrCfg.kWW bits)) init (0)
  val vpuRowIdx = Reg(UInt(prof.vecCfg.rowsW bits)) init (0)

  // Hardware (n, m, k) tile-loop registers for GEMM layers
  private val ddrOffW     = instrReg.wDdrOffset.getWidth
  private val (mTotW, nTotW, totalChunksW, kTilesW) = FoldedInstrCodec.gemmLoopWidths(plan)
  private val maxTileM    = cfg.maxTileM
  private val maxTileN    = cfg.maxTileN
  private val maxChunksK  = cfg.maxChunksK
  private val tileXW      = log2Up((prof.addrCfg.maxWOut + maxTileM) max 2)
  private val tileCW      = log2Up((prof.addrCfg.maxCChunks + maxChunksK) max 2)
  val tileNStart    = Reg(UInt(nTotW bits)) init (0)
  val tileMStart    = Reg(UInt(mTotW bits)) init (0)
  val tileKt        = Reg(UInt(kTilesW bits)) init (0)
  val tileKOff      = Reg(UInt(totalChunksW bits)) init (0)
  val tileWDdrOff     = Reg(UInt(ddrOffW bits)) init (0)
  val tileNBaseDdrOff = Reg(UInt(ddrOffW bits)) init (0)
  val tileABaseWord = Reg(UInt(sramAddrW bits)) init (0)
  val tileDstWord   = Reg(UInt(sramAddrW bits)) init (0)
  val tileYOut      = Reg(UInt(prof.addrCfg.hOutW bits)) init (0)
  val tileXOut      = Reg(UInt(tileXW bits)) init (0)
  val tileC         = Reg(UInt(tileCW bits)) init (0)
  val tileKx        = Reg(UInt(prof.addrCfg.kWW bits)) init (0)
  val tileKy        = Reg(UInt(prof.addrCfg.kHW bits)) init (0)
  val tileNormK     = RegInit(False)
  val tileNormM     = RegInit(False)
  val gemmPhase     = Reg(UInt(3 bits)) init (5)
  val loadPhase     = Reg(UInt(2 bits)) init (0)
  val hasVpuAlu      = plan.passes.exists(_.isInstanceOf[VpuAluPassDesc])
  val hasVpuSfu      = plan.passes.exists(_.isInstanceOf[VpuSfuPassDesc])
  val hasGlobalAvg   = plan.passes.exists(_.isInstanceOf[GlobalAvgPassDesc])
  val hasPool2d      = plan.passes.exists(_.isInstanceOf[Pool2dPassDesc])
  val hasLayerNorm   = plan.passes.exists { case r: RowNormPassDesc => r.isLayerNorm; case _ => false }
  val hasRowNorm     = plan.passes.exists(_.isInstanceOf[RowNormPassDesc])
  val hasCompact     = plan.passes.exists(_.isInstanceOf[CompactFlattenPassDesc])
  val hasConcat      = plan.passes.exists(_.isInstanceOf[ConcatPassDesc])
  val hasAxis0Concat = plan.passes.exists { case c: ConcatPassDesc => !c.isChannelAxis; case _ => false }
  val hasSpillStore  = plan.passes.exists { case s: DmaSpillPassDesc => s.isStore; case _ => false }
  val hasSpillLoad   = plan.passes.exists { case s: DmaSpillPassDesc => !s.isStore; case _ => false }
  val vpuAluPhase     = if (hasVpuAlu) Reg(UInt(3 bits)) init (0) else null
  val vpuSfuPhase     = if (hasVpuSfu) Reg(UInt(3 bits)) init (0) else null
  val poolPhase       = if (hasPool2d || hasGlobalAvg) Reg(UInt(3 bits)) init (0) else null
  val lnLoadPhase     = if (hasLayerNorm) Reg(UInt(2 bits)) init (0) else null
  val rowNormPhase    = if (hasRowNorm) Reg(UInt(3 bits)) init (0) else null
  val compactPhase    = if (hasCompact) Reg(UInt(2 bits)) init (0) else null
  val concatPhase     = if (hasConcat) Reg(UInt(2 bits)) init (0) else null
  val spillStorePhase = if (hasSpillStore) Reg(UInt(3 bits)) init (0) else null
  val spillLoadPhase  = Reg(UInt(2 bits)) init (0)
  val emitPhase     = Reg(UInt(3 bits)) init (0)
  val tileHasNextK  = RegInit(False)
  val tileHasNextM  = RegInit(False)
  val tileHasNextN  = RegInit(False)
  val catOutPos     = Reg(UInt(log2Up(macK max 2) bits)) init (0)
  val catInPos      = Reg(UInt(log2Up(((prof.addrCfg.maxCChunks * macK) max prof.vecCfg.maxRowElems max macK) + 1) bits)) init (0)

  // AXI 32-bit packing for SRAM_A <-> AXI4
  val a32PerWord    = aWordBits / 32
  val a32BufCap     = (a32PerWord max axiChunksPerBeat max 2)
  val a32Buf        = Vec(Reg(Bits(32 bits)) init (0), a32BufCap)
  val a32Cnt        = Reg(UInt(log2Up(a32BufCap + 1) bits)) init (0)
  val inChannels     = if (plan.inputShape.length >= 2) plan.inputShape.last else plan.inputShape.headOption.getOrElse(1)
  val inDenseUnpack  = (inChannels % macK) != 0
  val gapAccReg      = if (hasGlobalAvg) Reg(SInt(32 bits)) init (0) else null
  val inDenseElems  = plan.inputShape.product
  val elemsPer32    = 32 / elemBits
  val inElemSub     = if (inDenseUnpack) Reg(UInt(log2Up(elemsPer32 max 2) bits)) init (0) else null
  val inChanCnt     = if (inDenseUnpack) Reg(UInt(log2Up(inChannels + 1) bits)) init (0) else null
  val inSubK        = if (inDenseUnpack) Reg(UInt(log2Up(macK + 1) bits)) init (0) else null
  val inElemDone    = if (inDenseUnpack) Reg(UInt(log2Up(inDenseElems + 1) bits)) init (0) else null
  val inWordBuf     = if (inDenseUnpack) Vec(Reg(Bits(elemBits bits)) init (0), macK) else null
  val wAxiBuf       = Reg(Bits(axiDataW bits)) init (0)
  val wAxiStrb      = Reg(Bits(axiBytes bits)) init (0)
  val wChunkCnt     = Reg(UInt(log2Up(axiChunksPerBeat max 2) bits)) init (0)
  val wBufValid     = RegInit(False)
  val loadSkipCnt   = Reg(UInt(log2Up(axiChunksPerBeat max 2) bits)) init (0)

  val fsm = new StateMachine {
    val stateIdle: State = new State with EntryPoint {
      whenIsActive {
        busyReg := False
        when(io.start) {
          pc := 0
          wLoadedMask.foreach(_ := False)
          cntA := 0; a32Cnt := 0; loadPhase := 0; spillLoadPhase := 0
          if (inDenseUnpack) {
            inElemSub := 0; inChanCnt := 0; inSubK := 0; inElemDone := 0
            inWordBuf.foreach(_ := 0)
          }
          if (plan.inputInDdr) goto(stateFetchInstr) else goto(stateLoadInput)
        }
      }
    }

    val stateLoadInput: State = new State {
      whenIsActive {
        if (plan.inputInDdr) {
          goto(stateFetchInstr)
        } else {
        val targetWords = U(plan.inputWords, sramAddrW + 1 bits)
        when(!io.loadFromDdr) {
          io.inStream.ready := cntA < targetWords.resized
          when(io.inStream.fire) {
            aWrEn   := True
            aWrAddr := (U(plan.inputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
            aWrData := io.inStream.payload
            val nc = cntA + 1
            cntA := nc
            when(nc === targetWords.resized) {
              goto(stateFetchInstr)
            }
          }
        } otherwise {
          // AXI4 input fetch (supports both macK-aligned words and dense [H,W,C] DDR bytes)
          if (!inDenseUnpack) {
            val total32    = U(plan.inputWords * a32PerWord, 20 bits)
            val totalBeats = ((total32 +^ U(axiChunksPerBeat - 1)) / U(axiChunksPerBeat)).resize(17 bits)
            when(loadPhase === 0) {
              axiReader.io.cmd.valid         := !rBufValid
              axiReader.io.cmd.payload.addr  := io.inputDdrAddr
              axiReader.io.cmd.payload.beats := totalBeats
              when(axiReader.io.cmd.fire) { loadPhase := 1 }
            } otherwise {
              when(loadPhase === 1) {
                read32Stream.ready := True
                when(read32Stream.fire) {
                  if (a32PerWord == 1) {
                    for (k <- 0 until macK) aWrData(k) := read32Stream.payload(k * elemBits, elemBits bits)
                    aWrEn   := True
                    aWrAddr := (U(plan.inputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
                    val nc = cntA + 1
                    cntA := nc
                    when(nc === targetWords.resized) { loadPhase := 2 }
                  } else {
                    a32Buf(a32Cnt.resized) := read32Stream.payload
                    when(a32Cnt === U(a32PerWord - 1)) {
                      a32Cnt := 0
                      val full = Bits(aWordBits bits)
                      for (i <- 0 until a32PerWord - 1) full(i * 32, 32 bits) := a32Buf(i)
                      full((a32PerWord - 1) * 32, 32 bits) := read32Stream.payload
                      for (k <- 0 until macK) aWrData(k) := full(k * elemBits, elemBits bits)
                      aWrEn   := True
                      aWrAddr := (U(plan.inputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
                      val nc = cntA + 1
                      cntA := nc
                      when(nc === targetWords.resized) { loadPhase := 2 }
                    } otherwise {
                      a32Cnt := a32Cnt + 1
                    }
                  }
                }
              }
              when(loadPhase === 2 && !axiReader.io.axi.ar.valid && axiReader.io.cmd.ready) {
                rBufValid := False
                rChunkIdx := 0
                goto(stateFetchInstr)
              }
            }
          } else {
            val total32Val = (inDenseElems * elemBits + 31) / 32
            val totalBeats = U((total32Val + axiChunksPerBeat - 1) / axiChunksPerBeat, 17 bits)
            when(loadPhase === 0) {
              axiReader.io.cmd.valid         := !rBufValid
              axiReader.io.cmd.payload.addr  := io.inputDdrAddr
              axiReader.io.cmd.payload.beats := totalBeats
              when(axiReader.io.cmd.fire) { loadPhase := 1 }
            } elsewhen(loadPhase === 1) {
              when(read32Stream.valid) {
                val elBits = if (elemsPer32 == 1) read32Stream.payload(0, elemBits bits)
                             else read32Stream.payload.subdivideIn(elemBits bits)(inElemSub.resized)
                val nextBuf = Vec(Bits(elemBits bits), macK)
                for (k <- 0 until macK) nextBuf(k) := inWordBuf(k)
                nextBuf(inSubK.resized) := elBits

                val isChanLast = inChanCnt === U(inChannels - 1)
                val isWordFull = inSubK === U(macK - 1)
                val flushWord  = isChanLast || isWordFull
                val nextDone   = inElemDone + 1
                val allDone    = nextDone === U(inDenseElems)

                read32Stream.ready := (if (elemsPer32 == 1) True else (inElemSub === U(elemsPer32 - 1))) || allDone
                when(flushWord) {
                  aWrEn   := True
                  aWrAddr := (U(plan.inputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
                  aWrData := nextBuf
                  cntA    := cntA + 1
                  inWordBuf.foreach(_ := 0)
                  inSubK  := 0
                } otherwise {
                  inWordBuf := nextBuf
                  inSubK    := inSubK + 1
                }
                inChanCnt  := Mux(isChanLast, U(0, inChanCnt.getWidth bits), inChanCnt + 1)
                inElemDone := nextDone
                if (elemsPer32 > 1) {
                  inElemSub := Mux(inElemSub === U(elemsPer32 - 1), U(0, inElemSub.getWidth bits), inElemSub + 1)
                }
                when(allDone) { loadPhase := 2 }
              }
            } otherwise {
              when(!axiReader.io.axi.ar.valid && axiReader.io.cmd.ready) {
                rBufValid := False
                rChunkIdx := 0
                goto(stateFetchInstr)
              }
            }
          }
        }
        }
      }
    }

    val stateFetchInstr: State = new State {
      whenIsActive {
        when(pc >= U(plan.passes.length)) {
          cntA := 0; a32Cnt := 0; wChunkCnt := 0; wBufValid := False; wAxiBuf := 0; emitPhase := 0
          goto(stateEmitOutput)
        } otherwise {
          if (!plan.streamInstrFromDdr) {
            instrRomEn := True
            goto(stateDecodeInstr)
          } else {
            val addrW = axiConfig.addressWidth
            val fetchAddr = (io.weightDdrAddr + U(plan.instrDdrOffsetBytes, addrW bits) +
              (pc.resize(addrW) * U(instrStride, addrW bits)).resize(addrW)).resize(addrW)
            when(spillLoadPhase === 0) {
              axiReader.io.cmd.valid         := !rBufValid
              axiReader.io.cmd.payload.addr  := fetchAddr
              axiReader.io.cmd.payload.beats := U(instrBeats, 17 bits)
              when(axiReader.io.cmd.fire) {
                cntA           := 0
                spillLoadPhase := 1
              }
            } elsewhen(spillLoadPhase === 1) {
              read32Stream.ready := True
              when(read32Stream.fire) {
                for (c <- 0 until instr32s) {
                  val lo = c * 32
                  if (lo < instrBits) {
                    val w = (instrBits - lo) min 32
                    when(cntA === U(c)) {
                      instrFetchBuf(lo, w bits) := read32Stream.payload(0, w bits)
                    }
                  }
                }
                val nc = cntA + 1
                cntA := nc
                when(nc === U(instr32s)) { spillLoadPhase := 2 }
              }
            } otherwise {
              when(axiReader.io.cmd.ready) {
                rBufValid      := False
                rChunkIdx      := 0
                spillLoadPhase := 0
                goto(stateDecodeInstr)
              }
            }
          }
        }
      }
    }

    val stateDecodeInstr: State = new State {
      whenIsActive {
        // Initialize all execution-state sub-phases and scratch counters here rather than in
        // `onEntry` blocks, keeping them independent of the global `fsm_stateNext` cone.
        cntA := 0; cntB := 0; subCnt := 0; a32Cnt := 0
        gemmPhase := 5; gemmSramRdReg := False; gemmDoneFlag := False; packDoneFlag := False
        tileNStart := 0; tileMStart := 0; tileKt := 0; tileKOff := 0
        tileYOut := 0; tileXOut := 0; tileC := 0; tileKx := 0; tileKy := 0
        tileNormK := False; tileNormM := False
        if (hasVpuAlu) vpuAluPhase := 0
        if (hasVpuSfu) vpuSfuPhase := 0
        if (hasPool2d || hasGlobalAvg) poolPhase := 0
        if (hasLayerNorm) lnLoadPhase := 0
        if (hasRowNorm) rowNormPhase := 0
        if (hasCompact) compactPhase := 0
        if (hasConcat) concatPhase := 0
        if (hasSpillStore) spillStorePhase := 0
        spillLoadPhase := 0
        poolY := 0; poolX := 0; poolCC := 0; poolKy := 0; poolKx := 0
        vpuRowIdx := 0; catOutPos := 0; catInPos := 0
        wChunkCnt := 0; wBufValid := False; wAxiBuf := 0; wAxiStrb := 0; loadSkipCnt := 0
        if (inDenseUnpack) {
          inElemSub := 0; inChanCnt := 0; inSubK := 0; inWordBuf.foreach(_ := 0)
        }

        val instrBitsSrc = if (plan.streamInstrFromDdr) instrFetchBuf else instrRomData
        instrReg.assignFromBits(instrBitsSrc)
        val opcode = instrBitsSrc(0, 4 bits).asUInt
        switch(opcode) {
          is(FoldedOpcode.GEMM)                            { goto(stateExecGemm) }
          if (hasVpuAlu)     { is(FoldedOpcode.VPU_ALU)      { goto(stateExecVpuAlu) } }
          if (hasVpuSfu)     { is(FoldedOpcode.VPU_SFU)      { goto(stateExecVpuSfu) } }
          if (hasPool2d)     { is(FoldedOpcode.POOL2D)       { goto(stateExecPool2d) } }
          if (hasRowNorm)    { is(FoldedOpcode.SOFTMAX)      { goto(stateExecRowNorm) } }
          if (hasLayerNorm)  { is(FoldedOpcode.LAYERNORM)    { goto(stateExecLnLoadParam) } }
          if (hasCompact)    { is(FoldedOpcode.COMPACT_FLAT) { goto(stateExecCompact) } }
          if (hasSpillStore) { is(FoldedOpcode.DMA_STORE_A)  { goto(stateExecSpillStore) } }
          if (hasSpillLoad)  { is(FoldedOpcode.DMA_LOAD_A)   { goto(stateExecSpillLoad) } }
          if (hasConcat)     { is(FoldedOpcode.CONCAT)       { goto(stateExecConcat) } }
          if (hasGlobalAvg)  { is(FoldedOpcode.GLOBAL_AVG)   { goto(stateExecGlobalAvg) } }
        }
      }
    }

    // -------------------------------------------------------------------------
    // GEMM execution (hardware (n, m, k) tile loops + AXI weight/bias loader)
    // -------------------------------------------------------------------------
    val stateExecGemm: State = new State {
      whenIsActive {
        def clampTile(rem: UInt, maxTile: Int): UInt = {
          val targetW = log2Up(maxTile + 1)
          if ((BigInt(1) << rem.getWidth) - 1 <= maxTile) rem.resize(targetW)
          else {
            val cmpW = rem.getWidth max targetW
            Mux(rem.resize(cmpW) > U(maxTile, cmpW bits), U(maxTile, targetW bits), rem.resize(targetW))
          }
        }
        val tileCurN       = clampTile(instrReg.nTot - tileNStart, maxTileN)
        val tileCurM       = clampTile(instrReg.mTot - tileMStart, maxTileM)
        val tileCurChunksK = clampTile(instrReg.totalChunks - tileKOff, maxChunksK)
        val tileSeedAcc    = tileKt =/= 0
        val tileEmitOut    = !tileHasNextK
        val tileLastMask   = Mux(instrReg.isLinear && tileEmitOut, instrReg.curLastMask, B((1 << macK) - 1, macK bits))

        val tileNGrps = (if (isPow2(macN)) (tileCurN +^ U(macN - 1)) >> log2Up(macN)
                         else (tileCurN +^ U(macN - 1)) / U(macN)).resize(log2Up(cfg.maxNGrps + 1))
        val tileWWords    = (tileNGrps * tileCurChunksK).resize(log2Up((cfg.maxNGrps * cfg.maxChunksK) + 1))
        val wBytesRaw     = (tileWWords * U(wWordBits / 8)).resize(20 bits)
        val wAligned      = (((wBytesRaw +^ U(axiBytes - 1)) >> log2Up(axiBytes)) << log2Up(axiBytes)).resize(20 bits)
        val bsBytes       = (tileCurN * U(8)).resize(20 bits)
        val bsAligned     = (((bsBytes +^ U(axiBytes - 1)) >> log2Up(axiBytes)) << log2Up(axiBytes)).resize(20 bits)
        val tileTotalB    = (wAligned +^ bsAligned)
        val tileWDdrBytes = tileTotalB.resize(ddrOffW)
        val tileBeats     = (tileTotalB >> log2Up(axiBytes)).resize(17 bits)

        def safeNextFlag(nextVal: UInt, step: Int, bound: UInt): Bool = {
          val stepU = U(step)
          val cmpW  = nextVal.getWidth.max(stepU.getWidth).max(bound.getWidth) + 1
          (nextVal.resize(cmpW) + stepU.resize(cmpW)) < bound.resize(cmpW)
        }
        def nextKFlag(nextKt: UInt): Bool = safeNextFlag(nextKt, 1, instrReg.kTiles)
        def nextMFlag(nextM: UInt): Bool  = safeNextFlag(nextM, maxTileM, instrReg.mTot)
        def nextNFlag(nextN: UInt): Bool  = safeNextFlag(nextN, maxTileN, instrReg.nTot)

        when(gemmPhase === 5) {
          // Latch layer-base fields and initial tile-end flags after stateDecodeInstr registers instrReg
          tileBank        := instrReg.bank(0)
          tileWDdrOff     := instrReg.wDdrOffset
          tileNBaseDdrOff := instrReg.wDdrOffset
          tileABaseWord := instrReg.aBaseWord
          tileDstWord   := instrReg.dstBaseWord
          tileHasNextK  := nextKFlag(U(0, kTilesW bits))
          tileHasNextM  := nextMFlag(U(0, mTotW bits))
          tileHasNextN  := nextNFlag(U(0, nTotW bits))
          gemmPhase     := 0
        } elsewhen(gemmPhase === 0) {
          // Ensure weight bank is loaded via AXI4 if needed
          val needFetch = instrReg.needLoadW && (!wLoadedMask(tileBank.asUInt) || wBankOffset(tileBank.asUInt) =/= tileWDdrOff.resized)
          when(!needFetch) {
            activeBank := tileBank
            activeWIs4 := instrReg.wIs4Bit
            gemmPhase  := 2
          } elsewhen(!dmaWActive && axiReader.io.cmd.ready && !rBufValid) {
            axiReader.io.cmd.valid         := True
            axiReader.io.cmd.payload.addr  := (io.weightDdrAddr + tileWDdrOff.resize(axiConfig.addressWidth))
            axiReader.io.cmd.payload.beats := tileBeats
            when(axiReader.io.cmd.fire) {
              dmaWActive  := True
              dmaWBank    := tileBank
              dmaWTargetW := tileWWords.resized
              dmaWNCols   := tileCurN.resized
              dmaWIs4Bit  := instrReg.wIs4Bit
              dmaWPhase   := 1
              gemmPhase   := 1
            }
          }
        } elsewhen(gemmPhase === 1) {
          when(!dmaWActive && axiReader.io.cmd.ready) {
            rBufValid := False
            rChunkIdx := 0
            wLoadedMask(tileBank.asUInt) := True
            wBankOffset(tileBank.asUInt) := tileWDdrOff.resized
            activeBank := tileBank
            activeWIs4 := instrReg.wIs4Bit
            gemmPhase  := 2
          }
        } elsewhen(gemmPhase === 2) {
          // Trigger multi-cycle AddrGen2D setup (0 extra cycles for Linear layers)
          addrGen.io.cmdStart        := True
          addrGen.io.cmd.isLinear    := instrReg.isLinear
          addrGen.io.cmd.baseAddr    := tileABaseWord
          addrGen.io.cmd.hIn         := instrReg.hIn
          addrGen.io.cmd.wIn         := instrReg.wIn
          addrGen.io.cmd.wOut        := instrReg.wOut
          addrGen.io.cmd.cChunks     := instrReg.cChunks
          addrGen.io.cmd.wordsPerRow := instrReg.wordsPerRow
          addrGen.io.cmd.kH          := instrReg.kH
          addrGen.io.cmd.kW          := instrReg.kW
          addrGen.io.cmd.strideH     := instrReg.strideH
          addrGen.io.cmd.strideW     := instrReg.strideW
          addrGen.io.cmd.padTop      := instrReg.padTop
          addrGen.io.cmd.padLeft     := instrReg.padLeft
          addrGen.io.cmd.yOutStart   := tileYOut
          addrGen.io.cmd.xOutStart   := tileXOut.resize(prof.addrCfg.wOutW)
          addrGen.io.cmd.cStart      := tileC.resize(prof.addrCfg.cChunkW)
          addrGen.io.cmd.kxStart     := tileKx
          addrGen.io.cmd.kyStart     := tileKy
          addrGen.io.cmd.kStart      := tileKOff.resize(addrGen.io.cmd.kStart.getWidth)
          gemmPhase := 6
        } elsewhen(gemmPhase === 6) {
          // Wait for AddrGen2D setup, then issue GEMM command
          gemm.io.cmd.valid               := addrGen.io.setupReady
          gemm.io.cmd.payload.curM        := tileCurM
          gemm.io.cmd.payload.curN        := tileCurN
          gemm.io.cmd.payload.curChunksK  := tileCurChunksK
          gemm.io.cmd.payload.curLastMask := tileLastMask
          gemm.io.cmd.payload.seedFromAcc := tileSeedAcc
          gemm.io.cmd.payload.emitOut     := tileEmitOut

          val wordsPerRowOut = ((tileCurN +^ U(macK - 1)) >> log2Up(macK)).resize(sramAddrW + 2)
          when(gemm.io.cmd.fire) {
            wbAddr        := tileDstWord
            wbRow         := tileDstWord
            wordsLeft     := (tileCurM * wordsPerRowOut).resize(sramAddrW + 2)
            gemmDoneFlag  := False
            packDoneFlag  := !tileEmitOut
            gemmPhase     := 3
            gemmSramRdReg := True
          }
        } elsewhen(gemmPhase === 3) {
          // Run AddrGen2D reads (routed via gemmSramRdReg 2:1 mux) + PostQuant -> Packer -> SRAM_A writes
          addrGen.io.cmd.isLinear    := instrReg.isLinear
          addrGen.io.cmd.baseAddr    := tileABaseWord
          addrGen.io.cmd.hIn         := instrReg.hIn
          addrGen.io.cmd.wIn         := instrReg.wIn
          addrGen.io.cmd.wOut        := instrReg.wOut
          addrGen.io.cmd.cChunks     := instrReg.cChunks
          addrGen.io.cmd.wordsPerRow := instrReg.wordsPerRow
          addrGen.io.cmd.kH          := instrReg.kH
          addrGen.io.cmd.kW          := instrReg.kW
          addrGen.io.cmd.strideH     := instrReg.strideH
          addrGen.io.cmd.strideW     := instrReg.strideW
          addrGen.io.cmd.padTop      := instrReg.padTop
          addrGen.io.cmd.padLeft     := instrReg.padLeft
          addrGen.io.cmd.yOutStart   := tileYOut
          addrGen.io.cmd.xOutStart   := tileXOut.resize(prof.addrCfg.wOutW)
          addrGen.io.cmd.cStart      := tileC.resize(prof.addrCfg.cChunkW)
          addrGen.io.cmd.kxStart     := tileKx
          addrGen.io.cmd.kyStart     := tileKy
          addrGen.io.cmd.kStart      := tileKOff.resize(addrGen.io.cmd.kStart.getWidth)

          packer.io.curCols   := tileCurN.resized
          packerInMux         << postQuantOut
          packer.io.wordOut.ready := True

          when(packer.io.wordOut.fire) {
            aWrEn   := True
            aWrAddr := wbAddr
            aWrData := packer.io.wordOut.payload.data
            when(packer.io.wordOut.payload.isRowLast) {
              val nextRow = (wbRow + instrReg.dstRowStride).resize(sramAddrW)
              wbRow  := nextRow
              wbAddr := nextRow
            } otherwise {
              wbAddr := (wbAddr + 1).resize(sramAddrW)
            }
            val rem = wordsLeft - 1
            wordsLeft := rem
            when(rem === 0) { packDoneFlag := True }
          }
          when(gemm.io.done) { gemmDoneFlag := True }

          when(gemmDoneFlag && packDoneFlag) {
            gemmSramRdReg := False
            val nextWDdrOff = (tileWDdrOff + tileWDdrBytes).resize(ddrOffW)
            val nextBank    = !tileBank
            val mDstStep    = (instrReg.dstRowStride * U(maxTileM)).resize(sramAddrW)
            val mAStep      = (instrReg.cChunks * U(maxTileM)).resize(sramAddrW)

            when(tileHasNextK) {
              val nextKt = (tileKt + 1).resize(kTilesW)
              tileWDdrOff  := nextWDdrOff
              tileBank     := nextBank
              tileKt       := nextKt
              tileHasNextK := nextKFlag(nextKt)
              tileKOff     := (tileKOff + U(maxChunksK)).resized
              when(instrReg.isLinear) {
                gemmPhase := 0
              } otherwise {
                tileC     := (tileC + U(maxChunksK)).resized
                tileNormK := True
                tileNormM := False
                gemmPhase := 4
              }
            } elsewhen(tileHasNextM) {
              val nextM = (tileMStart + U(maxTileM)).resize(mTotW)
              // Reuse weights for the current nStart group across all spatial mStart tiles.
              tileWDdrOff  := tileNBaseDdrOff
              when(tileKt =/= 0) { tileBank := nextBank }
              tileKt       := 0
              tileHasNextK := nextKFlag(U(0, kTilesW bits))
              tileHasNextM := nextMFlag(nextM)
              tileKOff     := 0
              tileC        := 0
              tileKx       := 0
              tileKy       := 0
              tileMStart   := nextM
              tileDstWord  := (tileDstWord + mDstStep).resize(sramAddrW)
              when(instrReg.isLinear) {
                tileABaseWord := (tileABaseWord + mAStep).resize(sramAddrW)
                gemmPhase     := 0
              } otherwise {
                tileXOut  := (tileXOut + U(maxTileM)).resized
                tileNormK := False
                tileNormM := True
                gemmPhase := 4
              }
            } elsewhen(tileHasNextN) {
              val nextNStart = (tileNStart + U(maxTileN)).resize(nTotW)
              val nextDstN   = (instrReg.dstBaseWord + (nextNStart >> log2Up(macK)).resize(sramAddrW)).resize(sramAddrW)
              tileWDdrOff     := nextWDdrOff
              tileNBaseDdrOff := nextWDdrOff
              tileBank        := nextBank
              tileKt        := 0
              tileHasNextK  := nextKFlag(U(0, kTilesW bits))
              tileHasNextM  := nextMFlag(U(0, mTotW bits))
              tileHasNextN  := nextNFlag(nextNStart)
              tileKOff      := 0
              tileC         := 0
              tileKx        := 0
              tileKy        := 0
              tileMStart    := 0
              tileYOut      := 0
              tileXOut      := 0
              tileABaseWord := instrReg.aBaseWord
              tileNStart    := nextNStart
              tileDstWord   := nextDstN
              gemmPhase     := 0
            } otherwise {
              pc := pc + 1
              goto(stateFetchInstr)
            }
          }
        } elsewhen(gemmPhase === 4) {
          // Division-free coordinate normalization for Conv2D/Conv1D tile steps
          when(tileNormK) {
            when(tileC >= instrReg.cChunks.resize(tileCW)) {
              tileC := (tileC - instrReg.cChunks.resize(tileCW)).resized
              when((tileKx +^ U(1)) >= instrReg.kW) {
                tileKx := 0
                tileKy := (tileKy + 1).resized
              } otherwise {
                tileKx := (tileKx + 1).resized
              }
            } otherwise {
              tileNormK := False
              gemmPhase := 0
            }
          } elsewhen(tileNormM) {
            when(tileXOut >= instrReg.wOut.resize(tileXW)) {
              tileXOut := (tileXOut - instrReg.wOut.resize(tileXW)).resized
              tileYOut := (tileYOut + 1).resized
            } otherwise {
              tileNormM := False
              gemmPhase := 0
            }
          } otherwise {
            gemmPhase := 0
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // VPU ALU (Add / Relu / LeakyReLU / Abs / Mul / Sub) across SRAM_A words
    // -------------------------------------------------------------------------
    val stateExecVpuAlu: State = if (!hasVpuAlu) null else new State {
      whenIsActive {
        vpuOpt.foreach { vpu =>
          val isBinary = (if (prof.vecCfg.aluCfg.has(VecAluOp.Add)) instrReg.vpuSubOp === prof.vecCfg.aluCfg.opIndex(VecAluOp.Add) else False) ||
                         (if (prof.vecCfg.aluCfg.has(VecAluOp.Sub)) instrReg.vpuSubOp === prof.vecCfg.aluCfg.opIndex(VecAluOp.Sub) else False) ||
                         (if (prof.vecCfg.aluCfg.has(VecAluOp.Mul)) instrReg.vpuSubOp === prof.vecCfg.aluCfg.opIndex(VecAluOp.Mul) else False)
          val subsPerWord = macK / vecLanes

          when(vpuAluPhase === 0) {
            vpu.io.cmd.valid               := True
            vpu.io.cmd.payload.mode        := VectorCoreModeCode.ALU
            vpu.io.cmd.payload.aluOpId     := instrReg.vpuSubOp.resized
            vpu.io.cmd.payload.numRows     := instrReg.totalWords.resized
            vpu.io.cmd.payload.rowElems    := U(macK).resized
            vpu.io.cmd.payload.shift       := instrReg.shift.resized
            vpu.io.cmd.payload.acrossLanes := False
            when(vpu.io.cmd.fire) { vpuAluPhase := 1 }
          } elsewhen(vpuAluPhase === 1) {
            // Read A word
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
            vpuAluPhase := Mux(isBinary, U(2, 3 bits), U(3, 3 bits))
          } elsewhen(vpuAluPhase === 2) {
            // Latch A word, read B word
            wordBuf := sramARdRaw
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.srcBBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
            vpuAluPhase := 4
          } elsewhen(vpuAluPhase === 3) {
            wordBuf     := sramARdRaw
            subCnt      := 0
            vpuAluPhase := 5
          } elsewhen(vpuAluPhase === 4) {
            auxBuf      := sramARdRaw
            subCnt      := 0
            vpuAluPhase := 5
          } elsewhen(vpuAluPhase === 5) {
            // Feed `subsPerWord` slices to VPU, capture output slices
            vpu.io.inX.valid    := True
            vpu.io.inAuxA.valid := isBinary
            for (l <- 0 until vecLanes) {
              val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
              vpu.io.inX.payload(l).assignFromBits(wordBuf(idx))
              vpu.io.inAuxA.payload(l).assignFromBits(auxBuf(idx))
            }
            when(vpu.io.inX.fire && (!isBinary || vpu.io.inAuxA.fire)) { vpuAluPhase := 6 }
          } elsewhen(vpuAluPhase === 6) {
            vpu.io.out.ready := True
            when(vpu.io.out.fire) {
              val nextW = Vec(Bits(elemBits bits), macK)
              for (k <- 0 until macK) nextW(k) := wordBuf(k)
              for (l <- 0 until vecLanes) {
                val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
                nextW(idx) := vpu.io.out.payload(l).asBits
              }
              wordBuf := nextW
              when(subCnt === U(subsPerWord - 1)) {
                aWrEn   := True
                aWrAddr := (instrReg.dstBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                aWrData := nextW
                val nw = cntA + 1
                cntA := nw
                when(nw === instrReg.totalWords.resized) {
                  vpuAluPhase := 7
                } otherwise {
                  vpuAluPhase := 1
                }
              } otherwise {
                subCnt      := subCnt + 1
                vpuAluPhase := 5
              }
            }
          } elsewhen(vpuAluPhase === 7) {
            when(!vpu.io.busy) {
              pc := pc + 1
              goto(stateFetchInstr)
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // VPU SFU (Sigmoid / Tanh / Exp / Log / Sqrt) across SRAM_A words
    // -------------------------------------------------------------------------
    val stateExecVpuSfu: State = if (!hasVpuSfu) null else new State {
      whenIsActive {
        vpuOpt.foreach { vpu =>
          val subsPerWord = macK / vecLanes
          when(vpuSfuPhase === 0) {
            vpu.io.cmd.valid             := True
            vpu.io.cmd.payload.mode      := VectorCoreModeCode.SFU
            vpu.io.cmd.payload.sfuFuncId := instrReg.vpuSubOp.resized
            vpu.io.cmd.payload.numRows   := instrReg.totalWords.resized
            vpu.io.cmd.payload.rowElems  := U(macK).resized
            when(vpu.io.cmd.fire) { vpuSfuPhase := 1 }
          } elsewhen(vpuSfuPhase === 1) {
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
            vpuSfuPhase    := 2
          } elsewhen(vpuSfuPhase === 2) {
            wordBuf     := sramARdRaw
            subCnt      := 0
            vpuSfuPhase := 3
          } elsewhen(vpuSfuPhase === 3) {
            vpu.io.inX.valid := True
            for (l <- 0 until vecLanes) {
              val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
              vpu.io.inX.payload(l).assignFromBits(wordBuf(idx))
            }
            when(vpu.io.inX.fire) { vpuSfuPhase := 4 }
          } elsewhen(vpuSfuPhase === 4) {
            vpu.io.out.ready := True
            when(vpu.io.out.fire) {
              val nextW = Vec(Bits(elemBits bits), macK)
              for (k <- 0 until macK) nextW(k) := wordBuf(k)
              for (l <- 0 until vecLanes) {
                val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
                nextW(idx) := vpu.io.out.payload(l).asBits
              }
              wordBuf := nextW
              when(subCnt === U(subsPerWord - 1)) {
                aWrEn   := True
                aWrAddr := (instrReg.dstBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                aWrData := nextW
                val nw = cntA + 1
                cntA := nw
                when(nw === instrReg.totalWords.resized) {
                  vpuSfuPhase := 5
                } otherwise {
                  vpuSfuPhase := 1
                }
              } otherwise {
                subCnt      := subCnt + 1
                vpuSfuPhase := 3
              }
            }
          } elsewhen(vpuSfuPhase === 5) {
            when(!vpu.io.busy) {
              pc := pc + 1
              goto(stateFetchInstr)
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // STREAMED GLOBAL AVERAGE POOL (int32 partial sums in SRAM_A)
    // -------------------------------------------------------------------------
    val stateExecGlobalAvg: State = if (!hasGlobalAvg) null else new State {
      whenIsActive {
        val isFirst = instrReg.vpuSubOp(0)
        val isLast  = instrReg.vpuSubOp(1)
        val gapMulsAll = plan.passes.collect { case g: GlobalAvgPassDesc => g.avgMul }
        val mulW       = gapMulsAll.map(_.bitLength).foldLeft(prof.vecCfg.reduceCfg.avgMulW)(_ max _) max 1
        val prodW      = 32 + mulW + 1
        when(poolPhase === 0) {
          when(isFirst) {
            gapAccReg := 0
            cntA      := 0
            poolPhase := 2
          } otherwise {
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.srcBBaseWord + (poolCC.resize(sramAddrW) * U(macK)).resize(sramAddrW) + subCnt.resize(sramAddrW)).resize(sramAddrW)
            poolPhase      := 1
          }
        } elsewhen(poolPhase === 1) {
          gapAccReg := sramARdRaw.asBits.asSInt
          cntA      := 0
          poolPhase := 2
        } elsewhen(poolPhase === 2) {
          aRdEnNonGemm   := True
          aRdAddrNonGemm := (instrReg.aBaseWord + (cntA.resize(sramAddrW) * instrReg.cChunks.resize(sramAddrW)).resize(sramAddrW) + poolCC.resize(sramAddrW)).resize(sramAddrW)
          poolPhase      := 3
        } elsewhen(poolPhase === 3) {
          val laneElem = sramARdRaw(subCnt.resized).asSInt.resize(32)
          val nextAcc  = (gapAccReg + laneElem).resize(32)
          gapAccReg := nextAcc
          when((cntA + 1) < instrReg.totalWords.resized) {
            cntA      := cntA + 1
            poolPhase := 2
          } otherwise {
            when(!isLast) {
              aWrEn   := True
              aWrAddr := (instrReg.srcBBaseWord + (poolCC.resize(sramAddrW) * U(macK)).resize(sramAddrW) + subCnt.resize(sramAddrW)).resize(sramAddrW)
              for (k <- 0 until macK) aWrData(k) := nextAcc.asBits(k * elemBits, elemBits bits)
            } otherwise {
              val gapShifts = plan.passes.collect { case g: GlobalAvgPassDesc => g.avgShift }.distinct
              val gapMuls   = plan.passes.collect { case g: GlobalAvgPassDesc => g.avgMul }.distinct
              val prod      = if (gapMuls.length == 1) {
                if (gapMuls.head == BigInt(0)) nextAcc.resize(prodW)
                else (nextAcc * S(gapMuls.head, mulW + 1 bits)).resize(prodW)
              } else {
                val isPow2Div = instrReg.avgMul === 0
                val effMulS   = Mux(isPow2Div, S(1, mulW + 1 bits), instrReg.avgMul.resize(mulW + 1).intoSInt)
                (nextAcc * effMulS).resize(prodW)
              }
              val shifted   = if (gapShifts.length == 1) {
                val shConst = gapShifts.head
                if (gapMuls.length == 1 && gapMuls.head != BigInt(0) && cfg.rounding == spinalML.RoundingMode.Truncate) {
                  val magProd = (nextAcc.abs.resize(32) * U(gapMuls.head, mulW bits)).resize(prodW)
                  val qMag    = (magProd >> shConst).resize(prodW)
                  Mux(nextAcc.msb, -qMag.intoSInt, qMag.intoSInt).resize(prodW)
                } else {
                  spinalML.ops.RequantizeMath.shiftSaturate(prod, shConst, elemBits, cfg.rounding).resize(prodW)
                }
              } else {
                val sh        = instrReg.shift
                val truncated = (prod >> sh).resize(prodW)
                if (cfg.rounding == spinalML.RoundingMode.Truncate) {
                  val isPow2Div = instrReg.avgMul === 0
                  val magProd   = (nextAcc.abs.resize(32) * Mux(isPow2Div, U(1, mulW bits), instrReg.avgMul.resized)).resize(prodW)
                  val qMag      = (magProd >> sh).resize(prodW)
                  Mux(isPow2Div, truncated, Mux(nextAcc.msb, -qMag.intoSInt, qMag.intoSInt).resize(prodW))
                } else {
                  val maskSh   = (U(1, prodW bits) << sh).resize(prodW)
                  val halfMask = (maskSh >> 1).resize(prodW)
                  val guard    = (sh =/= 0) && ((prod.asUInt & halfMask) =/= 0)
                  val sticky   = (sh >= 2) && ((prod.asUInt & (halfMask - 1)) =/= 0)
                  val up       = guard && (sticky || truncated(0))
                  (truncated + Mux(up, S(1, prodW bits), S(0, prodW bits))).resize(prodW)
                }
              }
              val maxV = (1 << (elemBits - 1)) - 1
              val minV = -(1 << (elemBits - 1))
              val sat  = Mux(shifted > maxV, S(maxV, elemBits bits),
                         Mux(shifted < minV, S(minV, elemBits bits), shifted.resize(elemBits)))
              val nextBuf = Vec(Bits(elemBits bits), macK)
              for (k <- 0 until macK) nextBuf(k) := wordBuf(k)
              nextBuf(subCnt.resized) := sat.asBits
              wordBuf := nextBuf
              when(subCnt === U(macK - 1)) {
                aWrEn   := True
                aWrAddr := (instrReg.dstBaseWord + poolCC.resize(sramAddrW)).resize(sramAddrW)
                aWrData := nextBuf
              }
            }
            when(subCnt === U(macK - 1)) {
              subCnt := 0
              when(poolCC === (instrReg.cChunks - 1).resized) {
                pc := pc + 1
                goto(stateFetchInstr)
              } otherwise {
                poolCC    := poolCC + 1
                poolPhase := 0
              }
            } otherwise {
              subCnt    := subCnt + 1
              poolPhase := 0
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // POOL2D / POOL1D directly over SRAM_A via ReducePool (zero LineBuffer2D)
    // -------------------------------------------------------------------------
    val stateExecPool2d: State = if (!hasPool2d) null else new State {
      whenIsActive {
        vpuOpt.foreach { vpu =>
          val subsPerWord = macK / vecLanes
          val kTotalElems = (instrReg.kH * instrReg.kW * U(vecLanes)).resized
          val isAvgOp     = instrReg.vpuSubOp(0)
          val redKindMax  = if (prof.vecCfg.reduceCfg.kinds.contains(ReduceOpKind.Max)) prof.vecCfg.reduceCfg.kindIndex(ReduceOpKind.Max) else 0
          val redKindSum  = if (prof.vecCfg.reduceCfg.kinds.contains(ReduceOpKind.Sum)) prof.vecCfg.reduceCfg.kindIndex(ReduceOpKind.Sum) else 0

          when(poolPhase === 0) {
            vpu.io.cmd.valid               := True
            vpu.io.cmd.payload.mode        := VectorCoreModeCode.REDUCE
            vpu.io.cmd.payload.redKindId   := Mux(isAvgOp, U(redKindSum, prof.vecCfg.reduceCfg.kindIdW bits), U(redKindMax, prof.vecCfg.reduceCfg.kindIdW bits))
            vpu.io.cmd.payload.numRows     := 1
            vpu.io.cmd.payload.rowElems    := kTotalElems
            vpu.io.cmd.payload.shift       := instrReg.shift.resized
            vpu.io.cmd.payload.avgMul      := instrReg.avgMul
            vpu.io.cmd.payload.acrossLanes := False
            when(vpu.io.cmd.fire) { poolKy := 0; poolKx := 0; poolPhase := 1 }
          } elsewhen(poolPhase === 1) {
            val iy = (poolY * instrReg.poolStride + poolKy).resize(prof.addrCfg.hInW)
            val ix = (poolX * instrReg.poolStride + poolKx).resize(prof.addrCfg.wInW)
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.aBaseWord + (iy * instrReg.wordsPerRow).resize(sramAddrW) +
                               (ix * instrReg.cChunks).resize(sramAddrW) + poolCC.resize(sramAddrW)).resize(sramAddrW)
            poolPhase := 2
          } elsewhen(poolPhase === 2) {
            vpu.io.inX.valid := True
            for (l <- 0 until vecLanes) {
              val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
              vpu.io.inX.payload(l).assignFromBits(sramARdRaw(idx))
            }
            when(vpu.io.inX.fire) {
              when(poolKx === (instrReg.kW - 1).resized) {
                poolKx := 0
                when(poolKy === (instrReg.kH - 1).resized) {
                  poolKy    := 0
                  poolPhase := 3
                } otherwise {
                  poolKy    := poolKy + 1
                  poolPhase := 1
                }
              } otherwise {
                poolKx    := poolKx + 1
                poolPhase := 1
              }
            }
          } elsewhen(poolPhase === 3) {
            vpu.io.out.ready := True
            when(vpu.io.out.fire) {
              val nextW = Vec(Bits(elemBits bits), macK)
              for (k <- 0 until macK) nextW(k) := wordBuf(k)
              for (l <- 0 until vecLanes) {
                val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
                nextW(idx) := vpu.io.out.payload(l).asBits
              }
              wordBuf := nextW
              when(subCnt === U(subsPerWord - 1)) {
                val dstIdx = ((poolY * instrReg.wOut + poolX) * instrReg.cChunks + poolCC).resize(sramAddrW)
                aWrEn   := True
                aWrAddr := (instrReg.dstBaseWord + dstIdx).resize(sramAddrW)
                aWrData := nextW
                subCnt  := 0
                // Advance (poolCC, poolX, poolY)
                when(poolCC === (instrReg.cChunks - 1).resized) {
                  poolCC := 0
                  when(poolX === (instrReg.wOut - 1).resized) {
                    poolX := 0
                    when(poolY === (instrReg.hOut - 1).resized) {
                      poolPhase := 4
                    } otherwise {
                      poolY     := poolY + 1
                      poolPhase := 0
                    }
                  } otherwise {
                    poolX     := poolX + 1
                    poolPhase := 0
                  }
                } otherwise {
                  poolCC    := poolCC + 1
                  poolPhase := 0
                }
              } otherwise {
                subCnt    := subCnt + 1
                poolPhase := 0
              }
            }
          } elsewhen(poolPhase === 4) {
            when(!vpu.io.busy) {
              pc := pc + 1
              goto(stateFetchInstr)
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // LayerNorm parameter loader (gamma, beta from DDR -> VectorSfuCore)
    // -------------------------------------------------------------------------
    val stateExecLnLoadParam: State = if (!hasLayerNorm) null else new State {
      whenIsActive {
        vpuOpt.foreach { vpu =>
          val halfBytes  = vecLanes * (elemBits / 8)
          val beatBytesA = ((2 * halfBytes + axiBytes - 1) / axiBytes) * axiBytes
          val beat32s    = beatBytesA / 4
          val totalBeats = (instrReg.paramBeats * U(beatBytesA / axiBytes)).resize(17 bits)

          when(lnLoadPhase === 0) {
            axiReader.io.cmd.valid         := !rBufValid
            axiReader.io.cmd.payload.addr  := (io.weightDdrAddr + instrReg.wDdrOffset.resize(axiConfig.addressWidth))
            axiReader.io.cmd.payload.beats := totalBeats
            when(axiReader.io.cmd.fire) { lnLoadPhase := 1 }
          } otherwise {
            read32Stream.ready := True
            when(read32Stream.fire) {
              val nextBuf = Vec(Bits(32 bits), beat32s max 1)
              for (i <- 0 until (beat32s max 1)) nextBuf(i) := (if (i < (a32PerWord max 1)) a32Buf(i) else B(0, 32 bits))
              if (beat32s == 1) {
                val raw = read32Stream.payload
                vpu.io.paramWrEn := True
                vpu.io.paramAddr := cntA.resized
                for (l <- 0 until vecLanes) {
                  vpu.io.gammaIn(l).assignFromBits(raw(l * elemBits, elemBits bits))
                  vpu.io.betaIn(l).assignFromBits(raw(halfBytes * 8 + l * elemBits, elemBits bits))
                }
                val nc = cntA + 1
                cntA := nc
                when(nc === instrReg.paramBeats.resized) { lnLoadPhase := 2 }
              } else {
                // Assemble full beatBytesA
                when(a32Cnt.resize(log2Up(beat32s + 1)) === U(beat32s - 1)) {
                  a32Cnt := 0
                  val full = Bits(beat32s * 32 bits)
                  for (i <- 0 until beat32s - 1) full(i * 32, 32 bits) := a32Buf(i)
                  full((beat32s - 1) * 32, 32 bits) := read32Stream.payload
                  vpu.io.paramWrEn := True
                  vpu.io.paramAddr := cntA.resized
                  for (l <- 0 until vecLanes) {
                    vpu.io.gammaIn(l).assignFromBits(full(l * elemBits, elemBits bits))
                    vpu.io.betaIn(l).assignFromBits(full(halfBytes * 8 + l * elemBits, elemBits bits))
                  }
                  val nc = cntA + 1
                  cntA := nc
                  when(nc === instrReg.paramBeats.resized) { lnLoadPhase := 2 }
                } otherwise {
                  a32Buf(a32Cnt.resized) := read32Stream.payload
                  a32Cnt := a32Cnt + 1
                }
              }
            }
            when(lnLoadPhase === 2 && axiReader.io.cmd.ready) {
              rBufValid := False
              rChunkIdx := 0
              vpuRowIdx := 0; cntA := 0; subCnt := 0; cntB := 0; rowNormPhase := 0
              goto(stateExecRowNorm)
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // Softmax / LayerNorm execution over rows in SRAM_A
    // -------------------------------------------------------------------------
    val stateExecRowNorm: State = if (!hasRowNorm) null else new State {
      whenIsActive {
        vpuOpt.foreach { vpu =>
          val subsPerWord = macK / vecLanes
          val rowWords    = instrReg.cChunks.resize(sramAddrW + 2)
          val vpuBeats    = ((instrReg.vpuRowElems +^ U(vecLanes - 1)) / U(vecLanes)).resize(sramAddrW + 2)
          val vMode       = Mux(instrReg.opcode === FoldedOpcode.LAYERNORM, U(VectorCoreModeCode.LAYERNORM, 3 bits), U(VectorCoreModeCode.SOFTMAX, 3 bits))

          when(rowNormPhase === 0) {
            vpu.io.cmd.valid               := True
            vpu.io.cmd.payload.mode        := vMode
            vpu.io.cmd.payload.numRows     := 1
            vpu.io.cmd.payload.rowElems    := instrReg.vpuRowElems
            vpu.io.cmd.payload.shift       := instrReg.shift.resized
            vpu.io.cmd.payload.avgMul      := instrReg.avgMul
            vpu.io.cmd.payload.acrossLanes := False
            when(vpu.io.cmd.fire) { cntA := 0; cntB := 0; subCnt := 0; rowNormPhase := 1 }
          } elsewhen(rowNormPhase === 1) {
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (instrReg.aBaseWord + (vpuRowIdx * rowWords).resize(sramAddrW) + cntA.resize(sramAddrW)).resize(sramAddrW)
            rowNormPhase   := 2
          } elsewhen(rowNormPhase === 2) {
            wordBuf      := sramARdRaw
            subCnt       := 0
            rowNormPhase := 3
          } elsewhen(rowNormPhase === 3) {
            vpu.io.inX.valid := True
            for (l <- 0 until vecLanes) {
              val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
              vpu.io.inX.payload(l).assignFromBits(wordBuf(idx))
            }
            when(vpu.io.inX.fire) {
              val nb = cntB + 1
              cntB := nb
              when(nb === vpuBeats) {
                cntA         := 0
                cntB         := 0
                subCnt       := 0
                rowNormPhase := 4
              } elsewhen(subCnt === U(subsPerWord - 1)) {
                cntA         := cntA + 1
                subCnt       := 0
                rowNormPhase := 1
              } otherwise {
                subCnt := subCnt + 1
              }
            }
          } elsewhen(rowNormPhase === 4) {
            vpu.io.out.ready := True
            when(vpu.io.out.fire) {
              val nextW = Vec(Bits(elemBits bits), macK)
              for (k <- 0 until macK) nextW(k) := wordBuf(k)
              for (l <- 0 until vecLanes) {
                val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
                nextW(idx) := vpu.io.out.payload(l).asBits
              }
              wordBuf := nextW
              val nb = cntB + 1
              cntB := nb
              val isRowDone = nb === vpuBeats
              when(subCnt === U(subsPerWord - 1) || isRowDone) {
                aWrEn   := True
                aWrAddr := (instrReg.dstBaseWord + (vpuRowIdx * rowWords).resize(sramAddrW) + cntA.resize(sramAddrW)).resize(sramAddrW)
                aWrData := nextW
                cntA    := cntA + 1
                subCnt  := 0
                when(isRowDone) { rowNormPhase := 5 }
              } otherwise {
                subCnt := subCnt + 1
              }
            }
          } elsewhen(rowNormPhase === 5) {
            when(!vpu.io.busy) {
              val nr = vpuRowIdx + 1
              vpuRowIdx := nr
              when(nr === instrReg.vpuRows) {
                pc := pc + 1
                goto(stateFetchInstr)
              } otherwise {
                rowNormPhase := 0
              }
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // COMPACT_FLAT: Repacks (H*W, C) sparse words into dense flat (1, H*W*C) words
    // -------------------------------------------------------------------------
    val stateExecCompact: State = if (!hasCompact) null else new State {
      whenIsActive {
        val subsPerWord = macK / vecLanes
        val totalElems  = (instrReg.totalWords.resize(16) * instrReg.curCols.resize(16)).resize(16)
        packer.io.curCols       := totalElems.resized
        packer.io.wordOut.ready := True
        when(packer.io.wordOut.fire) {
          aWrEn   := True
          aWrAddr := (instrReg.dstBaseWord + cntB.resize(sramAddrW)).resize(sramAddrW)
          aWrData := packer.io.wordOut.payload.data
          cntB    := cntB + 1
        }

        when(compactPhase === 0) {
          aRdEnNonGemm   := True
          aRdAddrNonGemm := (instrReg.aBaseWord + (cntA * instrReg.cChunks).resize(sramAddrW) + poolCC.resize(sramAddrW)).resize(sramAddrW)
          compactPhase   := 1
        } elsewhen(compactPhase === 1) {
          wordBuf      := sramARdRaw
          subCnt       := 0
          compactPhase := 2
        } elsewhen(compactPhase === 2) {
          packerInMux.valid := True
          for (l <- 0 until vecLanes) {
            val idx = (subCnt.resize(log2Up(macK + 1)) * U(vecLanes) + U(l)).resize(log2Up(macK max 2))
            packerInMux.payload(l) := wordBuf(idx)
          }
          when(packerInMux.fire) {
            val elemPos = ((poolCC.resize(16) * U(macK)) + (subCnt.resize(16) * U(vecLanes)) + U(vecLanes)).resize(16)
            when(elemPos >= instrReg.curCols.resize(16)) {
              poolCC := 0
              val np = cntA + 1
              cntA := np
              when(np === instrReg.totalWords.resized) { compactPhase := 3 } otherwise { compactPhase := 0 }
            } elsewhen(subCnt === U(subsPerWord - 1)) {
              poolCC       := poolCC + 1
              compactPhase := 0
            } otherwise {
              subCnt := subCnt + 1
            }
          }
        } elsewhen(compactPhase === 3) {
          // Wait for packer tail word to flush
          val expWords = ((totalElems +^ U(macK - 1)) / U(macK)).resize(sramAddrW + 2)
          when(cntB === expWords) {
            pc := pc + 1
            goto(stateFetchInstr)
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // CONCAT: axis=0 (2-cycle word copy) or last/channel axis (exact lane pack)
    // -------------------------------------------------------------------------
    val stateExecConcat: State = if (!hasConcat) null else new State {
      whenIsActive {
        val isCh = if (hasAxis0Concat) instrReg.vpuSubOp === 1 else True
        when(!isCh) {
          // axis=0: copy totalWords from aBaseWord then dstRowStride words from srcBBaseWord
          val readingB = poolKy =/= 0
          when(concatPhase === 0) {
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (Mux(readingB, instrReg.srcBBaseWord, instrReg.aBaseWord) + cntA.resize(sramAddrW)).resize(sramAddrW)
            concatPhase    := 1
          } elsewhen(concatPhase === 1) {
            aWrEn   := True
            aWrAddr := (instrReg.dstBaseWord + Mux(readingB, instrReg.totalWords.resize(sramAddrW), U(0, sramAddrW bits)) + cntA.resize(sramAddrW)).resize(sramAddrW)
            aWrData := sramARdRaw
            val nextCnt = cntA + 1
            val limit = Mux(readingB, instrReg.dstRowStride.resize(sramAddrW + 2), instrReg.totalWords.resize(sramAddrW + 2))
            when(nextCnt === limit) {
              when(!readingB) {
                cntA        := 0
                poolKy      := 1
                concatPhase := 0
              } otherwise {
                pc := pc + 1
                goto(stateFetchInstr)
              }
            } otherwise {
              cntA        := nextCnt
              concatPhase := 0
            }
          }
        } otherwise {
          // channel/last axis: for each row cntA, pack chA elems of A then chB elems of B
          val readingB = poolKy =/= 0
          when(concatPhase === 0) {
            val base      = Mux(readingB, instrReg.srcBBaseWord, instrReg.aBaseWord)
            val rowStride = Mux(readingB, instrReg.dstRowStride, instrReg.cChunks.resize(sramAddrW))
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (base + (cntA.resize(sramAddrW) * rowStride).resize(sramAddrW) + poolCC.resize(sramAddrW)).resize(sramAddrW)
            concatPhase    := 1
          } elsewhen(concatPhase === 1) {
            wordBuf     := sramARdRaw
            concatPhase := 2
          } elsewhen(concatPhase === 2) {
            val srcLane  = if (macK == 1) U(0, 1 bit) else catInPos(log2Up(macK) - 1 downto 0)
            val curElem  = wordBuf(srcLane.resized)
            val sideLen  = Mux(readingB, instrReg.vpuRowElems.resize(catInPos.getWidth), instrReg.curCols.resize(catInPos.getWidth))
            val nextIn   = catInPos + 1
            val endSide  = nextIn === sideLen
            val endRow   = readingB && endSide
            val wordFull = catOutPos === U(macK - 1, catOutPos.getWidth bits)
            val doFlush  = wordFull || endRow

            when(doFlush) {
              aWrEn   := True
              aWrAddr := (instrReg.dstBaseWord + cntB.resize(sramAddrW)).resize(sramAddrW)
              for (k <- 0 until macK) {
                aWrData(k) := Mux(
                  U(k, catOutPos.getWidth + 1 bits) < catOutPos.resize(catOutPos.getWidth + 1),
                  auxBuf(k),
                  Mux(U(k, catOutPos.getWidth + 1 bits) === catOutPos.resize(catOutPos.getWidth + 1), curElem, B(0, elemBits bits))
                )
              }
              cntB      := cntB + 1
              catOutPos := 0
            } otherwise {
              auxBuf(catOutPos.resized) := curElem
              catOutPos := (catOutPos + 1).resized
            }

            when(endRow) {
              val nextRow = cntA + 1
              when(nextRow === instrReg.totalWords.resized) {
                pc := pc + 1
                goto(stateFetchInstr)
              } otherwise {
                cntA        := nextRow
                poolKy      := 0
                poolCC      := 0
                catInPos    := 0
                concatPhase := 0
              }
            } elsewhen(endSide) {
              poolKy      := 1
              poolCC      := 0
              catInPos    := 0
              concatPhase := 0
            } otherwise {
              catInPos := nextIn
              when(srcLane === U(macK - 1, srcLane.getWidth bits)) {
                poolCC      := poolCC + 1
                concatPhase := 0
              }
            }
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // Spill DMA (SRAM_A <-> DDR scratch)
    // -------------------------------------------------------------------------
    val stateExecSpillStore: State = if (!hasSpillStore) null else new State {
      whenIsActive {
        val targetWords = instrReg.totalWords
        val baseDdr     = Mux(instrReg.vpuSubOp(0), io.outputDdrAddr, io.spillDdrAddr)
        val rawOff      = (baseDdr + instrReg.wDdrOffset.resize(axiConfig.addressWidth)).resize(axiConfig.addressWidth)
        val headSkip32  = if (axiChunksPerBeat == 1) U(0, 1 bit) else (rawOff >> 2).resize(log2Up(axiChunksPerBeat))
        val alignedAddr = (rawOff >> log2Up(axiBytes)) << log2Up(axiBytes)
        val total32     = (targetWords * U(a32PerWord)).resize(20 bits)
        val totalBeats  = ((total32 +^ headSkip32.resize(20 bits) +^ U(axiChunksPerBeat - 1)) / U(axiChunksPerBeat)).resize(17 bits)
        when(spillStorePhase === 0) {
          axiWriter.io.cmd.valid         := True
          axiWriter.io.cmd.payload.addr  := alignedAddr.resize(axiConfig.addressWidth)
          axiWriter.io.cmd.payload.beats := totalBeats
          when(axiWriter.io.cmd.fire) {
            wChunkCnt       := headSkip32.resized
            wAxiBuf         := 0
            wAxiStrb        := 0
            spillStorePhase := 1
          }
        } elsewhen(spillStorePhase === 1) {
          when(wBufValid) {
            axiWriter.io.data.valid   := True
            axiWriter.io.data.payload := wAxiBuf
            axiWriter.io.strb         := wAxiStrb
            when(axiWriter.io.data.fire) {
              wBufValid := False
              wAxiBuf   := 0
              wAxiStrb  := 0
              when(cntA === targetWords.resized) { spillStorePhase := 4 }
            }
          } elsewhen(cntA < targetWords.resized) {
            aRdEnNonGemm    := True
            aRdAddrNonGemm  := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
            spillStorePhase := 2
          } otherwise {
            spillStorePhase := 4
          }
        } elsewhen(spillStorePhase === 2) {
          wordBuf         := sramARdRaw
          a32Cnt          := 0
          spillStorePhase := 3
        } elsewhen(spillStorePhase === 3) {
          val word32 = Bits(32 bits)
          val baseK  = (a32Cnt.resize(log2Up(macK + 1)) * U(32 / elemBits)).resize(log2Up(macK max 2))
          for (i <- 0 until (32 / elemBits)) word32(i * elemBits, elemBits bits) := wordBuf((baseK + U(i)).resized)
          if (axiChunksPerBeat == 1) {
            axiWriter.io.data.valid   := True
            axiWriter.io.data.payload := word32
            when(axiWriter.io.data.fire) {
              when(a32Cnt === U(a32PerWord - 1)) {
                val nc = cntA + 1
                cntA := nc
                when(nc === targetWords.resized) { spillStorePhase := 4 } otherwise { spillStorePhase := 1 }
              } otherwise {
                a32Cnt := a32Cnt + 1
              }
            }
          } else {
            for (c <- 0 until axiChunksPerBeat) {
              when(wChunkCnt === U(c)) {
                wAxiBuf(c * 32, 32 bits) := word32
                wAxiStrb(c * 4, 4 bits)  := B(0xF, 4 bits)
              }
            }
            val isLastWordChunk = (cntA === (targetWords - 1).resized) && (a32Cnt === U(a32PerWord - 1))
            when(wChunkCnt === U(axiChunksPerBeat - 1) || isLastWordChunk) {
              wChunkCnt := 0
              wBufValid := True
            } otherwise {
              wChunkCnt := wChunkCnt + 1
            }
            when(a32Cnt === U(a32PerWord - 1)) {
              cntA            := cntA + 1
              spillStorePhase := 1
            } otherwise {
              a32Cnt := a32Cnt + 1
            }
          }
        } elsewhen(spillStorePhase === 4) {
          when(!axiWriter.io.busy) {
            pc := pc + 1
            goto(stateFetchInstr)
          }
        }
      }
    }

    val stateExecSpillLoad: State = if (!hasSpillLoad) null else new State {
      whenIsActive {
        val isDensePrim = if (inDenseUnpack) instrReg.vpuSubOp(0) else False
        val baseDdr     = Mux(instrReg.vpuSubOp(0), io.inputDdrAddr, io.spillDdrAddr)
        val rawOff      = (baseDdr + instrReg.wDdrOffset.resize(axiConfig.addressWidth)).resize(axiConfig.addressWidth)
        val headSkip32  = if (axiChunksPerBeat == 1) U(0, 1 bit) else (rawOff >> 2).resize(log2Up(axiChunksPerBeat))
        val alignedAddr = (rawOff >> log2Up(axiBytes)) << log2Up(axiBytes)
        val total32     = if (!inDenseUnpack) {
          (instrReg.totalWords * U(a32PerWord)).resize(20 bits)
        } else {
          val inCChunks  = (inChannels + macK - 1) / macK
          val inPixels   = if (inCChunks == 1) instrReg.totalWords else (instrReg.totalWords / U(inCChunks)).resize(sramAddrW + 1)
          val denseBytes = (inPixels * U(inChannels * (elemBits / 8))).resize(22 bits)
          val dense32    = ((denseBytes +^ U(3)) >> 2).resize(20 bits)
          Mux(isDensePrim, dense32, (instrReg.totalWords * U(a32PerWord)).resize(20 bits))
        }
        val totalBeats  = ((total32 +^ headSkip32.resize(20 bits) +^ U(axiChunksPerBeat - 1)) / U(axiChunksPerBeat)).resize(17 bits)
        when(spillLoadPhase === 0) {
          axiReader.io.cmd.valid         := !rBufValid
          axiReader.io.cmd.payload.addr  := alignedAddr.resize(axiConfig.addressWidth)
          axiReader.io.cmd.payload.beats := totalBeats
          when(axiReader.io.cmd.fire) {
            loadSkipCnt    := headSkip32.resized
            spillLoadPhase := 1
          }
        } otherwise {
          if (inDenseUnpack) {
            when(spillLoadPhase === 1) {
              when(loadSkipCnt =/= 0) {
                read32Stream.ready := True
                when(read32Stream.fire) { loadSkipCnt := loadSkipCnt - 1 }
              } elsewhen(isDensePrim) {
                when(read32Stream.valid) {
                  val elBits = if (elemsPer32 == 1) read32Stream.payload(0, elemBits bits)
                               else read32Stream.payload.subdivideIn(elemBits bits)(inElemSub.resized)
                  val nextBuf = Vec(Bits(elemBits bits), macK)
                  for (k <- 0 until macK) nextBuf(k) := inWordBuf(k)
                  nextBuf(inSubK.resized) := elBits

                  val isChanLast = inChanCnt === U(inChannels - 1)
                  val isWordFull = inSubK === U(macK - 1)
                  val flushWord  = isChanLast || isWordFull
                  val nc         = cntA + 1
                  val allDone    = flushWord && (nc === instrReg.totalWords.resized)

                  read32Stream.ready := (if (elemsPer32 == 1) True else (inElemSub === U(elemsPer32 - 1))) || allDone
                  when(flushWord) {
                    aWrEn   := True
                    aWrAddr := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                    aWrData := nextBuf
                    cntA    := nc
                    inWordBuf.foreach(_ := 0)
                    inSubK  := 0
                  } otherwise {
                    inWordBuf := nextBuf
                    inSubK    := inSubK + 1
                  }
                  inChanCnt := Mux(isChanLast, U(0, inChanCnt.getWidth bits), inChanCnt + 1)
                  if (elemsPer32 > 1) {
                    inElemSub := Mux(inElemSub === U(elemsPer32 - 1), U(0, inElemSub.getWidth bits), inElemSub + 1)
                  }
                  when(allDone) { spillLoadPhase := 2 }
                }
              } otherwise {
                read32Stream.ready := True
                when(read32Stream.fire) {
                  if (a32PerWord == 1) {
                    for (k <- 0 until macK) aWrData(k) := read32Stream.payload(k * elemBits, elemBits bits)
                    aWrEn   := True
                    aWrAddr := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                    val nc = cntA + 1
                    cntA := nc
                    when(nc === instrReg.totalWords.resized) { spillLoadPhase := 2 }
                  } else {
                    a32Buf(a32Cnt.resized) := read32Stream.payload
                    when(a32Cnt === U(a32PerWord - 1)) {
                      a32Cnt := 0
                      val full = Bits(aWordBits bits)
                      for (i <- 0 until a32PerWord - 1) full(i * 32, 32 bits) := a32Buf(i)
                      full((a32PerWord - 1) * 32, 32 bits) := read32Stream.payload
                      for (k <- 0 until macK) aWrData(k) := full(k * elemBits, elemBits bits)
                      aWrEn   := True
                      aWrAddr := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                      val nc = cntA + 1
                      cntA := nc
                      when(nc === instrReg.totalWords.resized) { spillLoadPhase := 2 }
                    } otherwise {
                      a32Cnt := a32Cnt + 1
                    }
                  }
                }
              }
            }
          } else {
            read32Stream.ready := True
            when(spillLoadPhase === 1 && read32Stream.fire) {
              when(loadSkipCnt =/= 0) {
                loadSkipCnt := loadSkipCnt - 1
              } otherwise {
                if (a32PerWord == 1) {
                  for (k <- 0 until macK) aWrData(k) := read32Stream.payload(k * elemBits, elemBits bits)
                  aWrEn   := True
                  aWrAddr := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                  val nc = cntA + 1
                  cntA := nc
                  when(nc === instrReg.totalWords.resized) { spillLoadPhase := 2 }
                } else {
                  a32Buf(a32Cnt.resized) := read32Stream.payload
                  when(a32Cnt === U(a32PerWord - 1)) {
                    a32Cnt := 0
                    val full = Bits(aWordBits bits)
                    for (i <- 0 until a32PerWord - 1) full(i * 32, 32 bits) := a32Buf(i)
                    full((a32PerWord - 1) * 32, 32 bits) := read32Stream.payload
                    for (k <- 0 until macK) aWrData(k) := full(k * elemBits, elemBits bits)
                    aWrEn   := True
                    aWrAddr := (instrReg.aBaseWord + cntA.resize(sramAddrW)).resize(sramAddrW)
                    val nc = cntA + 1
                    cntA := nc
                    when(nc === instrReg.totalWords.resized) { spillLoadPhase := 2 }
                  } otherwise {
                    a32Cnt := a32Cnt + 1
                  }
                }
              }
            }
          }
          when(spillLoadPhase === 2 && axiReader.io.cmd.ready) {
            rBufValid      := False
            rChunkIdx      := 0
            spillLoadPhase := 0
            pc             := pc + 1
            goto(stateFetchInstr)
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // Final output drain: SRAM_A[outputBaseWord..] -> AXI4 DDR or io.outStream
    // -------------------------------------------------------------------------
    val stateEmitOutput: State = new State {
      whenIsActive {
        val targetWords = U(plan.outputWords, sramAddrW + 1 bits)
        when(!io.writeToDdr) {
          when(emitPhase === 0) {
            aRdEnNonGemm   := True
            aRdAddrNonGemm := (U(plan.outputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
            emitPhase      := 1
          } elsewhen(emitPhase === 1) {
            io.outStream.valid   := True
            io.outStream.payload := sramARdRaw
            when(io.outStream.fire) {
              val nc = cntA + 1
              cntA := nc
              when(nc === targetWords.resized) {
                donePulse := True
                goto(stateIdle)
              } otherwise {
                emitPhase := 0
              }
            }
          }
        } otherwise {
          val total32    = U(plan.outputWords * a32PerWord, 20 bits)
          val totalBeats = ((total32 +^ U(axiChunksPerBeat - 1)) / U(axiChunksPerBeat)).resize(17 bits)
          when(emitPhase === 0) {
            axiWriter.io.cmd.valid         := True
            axiWriter.io.cmd.payload.addr  := io.outputDdrAddr
            axiWriter.io.cmd.payload.beats := totalBeats
            when(axiWriter.io.cmd.fire) { emitPhase := 1 }
          } elsewhen(emitPhase === 1) {
            when(!wBufValid && cntA < targetWords.resized) {
              aRdEnNonGemm   := True
              aRdAddrNonGemm := (U(plan.outputBaseWord, sramAddrW bits) + cntA.resize(sramAddrW)).resize(sramAddrW)
              emitPhase      := 2
            } elsewhen(wBufValid) {
              axiWriter.io.data.valid   := True
              axiWriter.io.data.payload := wAxiBuf
              when(axiWriter.io.data.fire) {
                wBufValid := False
                wAxiBuf   := 0
                when(cntA === targetWords.resized) { emitPhase := 4 }
              }
            } elsewhen(cntA === targetWords.resized) {
              emitPhase := 4
            }
          } elsewhen(emitPhase === 2) {
            wordBuf   := sramARdRaw
            a32Cnt    := 0
            emitPhase := 3
          } elsewhen(emitPhase === 3) {
            val word32 = Bits(32 bits)
            val baseK  = (a32Cnt.resize(log2Up(macK + 1)) * U(32 / elemBits)).resize(log2Up(macK max 2))
            for (i <- 0 until (32 / elemBits)) word32(i * elemBits, elemBits bits) := wordBuf((baseK + U(i)).resized)
            val nextAxi = wAxiBuf
            if (axiChunksPerBeat == 1) {
              axiWriter.io.data.valid   := True
              axiWriter.io.data.payload := word32
              when(axiWriter.io.data.fire) {
                when(a32Cnt === U(a32PerWord - 1)) {
                  val nc = cntA + 1
                  cntA := nc
                  when(nc === targetWords.resized) { emitPhase := 4 } otherwise { emitPhase := 1 }
                } otherwise {
                  a32Cnt := a32Cnt + 1
                }
              }
            } else {
              for (c <- 0 until axiChunksPerBeat) {
                when(wChunkCnt === U(c)) {
                  wAxiBuf(c * 32, 32 bits) := word32
                }
              }
              val isLastWordChunk = (cntA === (targetWords - 1).resized) && (a32Cnt === U(a32PerWord - 1))
              when(wChunkCnt === U(axiChunksPerBeat - 1) || isLastWordChunk) {
                wChunkCnt := 0
                wBufValid := True
              } otherwise {
                wChunkCnt := wChunkCnt + 1
              }
              when(a32Cnt === U(a32PerWord - 1)) {
                val nc = cntA + 1
                cntA := nc
                emitPhase := 1
              } otherwise {
                a32Cnt := a32Cnt + 1
              }
            }
          } elsewhen(emitPhase === 4) {
            when(!axiWriter.io.busy) {
              donePulse := True
              goto(stateIdle)
            }
          }
        }
      }
    }
  }
}
