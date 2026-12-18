// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinal.lib.fsm._
import spinalML.dsp.{DspConfig, DspMul}
import spinalML.dtypes.FloatML

/**
 * Hardware sizing parameters for a shared [[GemmEngine]].
 *
 * Physical compute shape is fixed at elaboration (`macN * macK` MACs/cycle),
 * while logical matrix tile dimensions `(curM, curN, curChunksK)` are supplied
 * dynamically at runtime via [[GemmCmd]].
 */
case class GemmEngineConfig(
  macN: Int = 4,
  macK: Int = 4,
  outLanes: Int = 1,
  maxTileM: Int = 32,
  maxTileN: Int = 32,
  maxTileK: Int = 64,
  pipelineTree: Boolean = true,
  dspConfig: DspConfig = DspConfig.default
) {
  require(macN >= 1, s"GemmEngineConfig: macN=$macN must be >= 1")
  require(macK >= 1, s"GemmEngineConfig: macK=$macK must be >= 1")
  require(outLanes >= 1 && macN % outLanes == 0,
    s"GemmEngineConfig: outLanes=$outLanes must be >= 1 and divide macN=$macN")
  require(maxTileM >= 1 && maxTileN >= 1 && maxTileK >= 1,
    "GemmEngineConfig: maxTileM/N/K must all be >= 1")

  val maxChunksK: Int = (maxTileK + macK - 1) / macK
  val maxNGrps: Int   = (maxTileN + macN - 1) / macN
}

/**
 * Runtime tile command for [[GemmEngine]].
 *
 * Computes `C[0..curM-1, 0..curN-1] += A[0..curM-1, 0..K-1] * W[0..K-1, 0..curN-1]`
 * across `curChunksK = ceil(K / macK)` K-chunks per `(row, colGroup)`.
 */
case class GemmCmd(cfg: GemmEngineConfig) extends Bundle {
  val curM        = UInt(log2Up(cfg.maxTileM + 1) bits)
  val curN        = UInt(log2Up(cfg.maxTileN + 1) bits)
  val curChunksK  = UInt(log2Up(cfg.maxChunksK + 1) bits)
  val curLastMask = Bits(cfg.macK bits)
  val seedFromAcc = Bool()
  val emitOut     = Bool()
}

/**
 * Synchronous 1-cycle-latency SRAM read port for tile A (`[M, chunksK]` vectors of `macK`).
 *
 * Exposing `(row, kChunk)` directly lets downstream `AddrGen2D` translate row/kChunk
 * indices into 2D convolution patches in `SRAM_A` with zero intermediate copy.
 */
case class GemmAReadPort[T <: Data](dataType: HardType[T], cfg: GemmEngineConfig) extends Bundle with IMasterSlave {
  val valid  = Bool()
  val row    = UInt(log2Up(cfg.maxTileM max 2) bits)
  val kChunk = UInt(log2Up(cfg.maxChunksK max 2) bits)
  val data   = Vec(dataType, cfg.macK)

  override def asMaster(): Unit = {
    out(valid, row, kChunk)
    in(data)
  }
}

/**
 * Synchronous 1-cycle-latency SRAM read port for weight tiles `W`.
 *
 * Layout: `(nGrp * curChunksK + kChunk)` addresses one group of `macN` columns,
 * each holding `macK` packed elements.
 */
case class GemmWReadPort[T <: Data](dataType: HardType[T], cfg: GemmEngineConfig) extends Bundle with IMasterSlave {
  val valid = Bool()
  val addr  = UInt(log2Up((cfg.maxNGrps * cfg.maxChunksK) max 2) bits)
  val data  = Vec(Vec(dataType, cfg.macK), cfg.macN)

  override def asMaster(): Unit = {
    out(valid, addr)
    in(data)
  }
}

case class GemmOutGroup[TAcc <: Data](accType: HardType[TAcc], macN: Int) extends Bundle {
  val data      = Vec(accType, macN)
  val validCols = UInt(log2Up(macN + 1) bits)
}

/**
 * Parametric, runtime-shaped GEMM engine (`macN x macK` MACs/cycle).
 *
 * Replaces the legacy `parallelN` boolean and redundant double-buffering of `MatmulOp`:
 * - Single-level synchronous SRAM read contract (`aPort`, `wPort`, 1-cycle `readSync`).
 * - Fixed `macN * macK` MAC array + pipelined adder trees.
 * - Accumulates each `(row, nGrp)` sequentially along `kChunk` in `macN` scalar registers
 *   and uses a single BSRAM-backed `accMem` only for multi-pass K tiling (`seedFromAcc` / `!emitOut`).
 * - Zero pipeline stalls: backpressure on `io.out` reserves `outFifo` slots upfront via
 *   `inFlightLastK`, keeping `DspMul` and `readSync` stages continuously advancing.
 */
case class GemmEngine[T <: Data, TAcc <: Data](
  dataType: HardType[T],
  accType: HardType[TAcc],
  cfg: GemmEngineConfig
) extends Component {

  private val macN       = cfg.macN
  private val macK       = cfg.macK
  private val outLanes   = cfg.outLanes
  private val maxNGrps   = cfg.maxNGrps
  private val maxChunksK = cfg.maxChunksK
  private val treeLat    = if (cfg.pipelineTree) log2Up(macK) else 0
  private val totalLat   = 2 + treeLat
  private val rowW       = log2Up(cfg.maxTileM max 2)
  private val nGrpW      = log2Up(maxNGrps max 2)
  private val kChunkW    = log2Up(maxChunksK max 2)
  private val slotW      = log2Up((cfg.maxTileM * maxNGrps) max 2)
  private val wAddrW     = log2Up((maxNGrps * maxChunksK) max 2)

  // Power-of-two FIFO deep enough to absorb full in-flight pipeline depth + bursts.
  private val fifoDepth  = 1 << log2Up(totalLat + 4)

  val io = new Bundle {
    val cmd   = slave(Stream(GemmCmd(cfg)))
    val aPort = master(GemmAReadPort(dataType, cfg))
    val wPort = master(GemmWReadPort(dataType, cfg))
    val out   = master(Stream(Vec(accType, outLanes)))
    val busy  = spinal.core.out(Bool())
    val done  = spinal.core.out(Bool())
  }

  private def addAcc(lhs: TAcc, rhs: TAcc): TAcc = (lhs, rhs) match {
    case (a: SInt, b: SInt)       => (a + b).resized.asInstanceOf[TAcc]
    case (a: UInt, b: UInt)       => (a + b).resized.asInstanceOf[TAcc]
    case (a: FloatML, b: FloatML) => spinalML.utils.Float.add(a, b).asInstanceOf[TAcc]
    case _ =>
      throw new IllegalArgumentException(s"GemmEngine: unsupported accType ${accType().getClass.getSimpleName}")
  }

  private def buildAdderTree(inputs: Seq[TAcc], enable: Bool): TAcc = {
    if (inputs.length == 1) return inputs.head
    val nextEnable = if (cfg.pipelineTree) RegNext(enable, init = False) else enable
    val nextStage = inputs.grouped(2).map { group =>
      val value = if (group.length == 2) addAcc(group.head, group(1)) else group.head
      if (cfg.pipelineTree) RegNextWhen(value, enable, init = value.getZero) else value
    }.toSeq
    buildAdderTree(nextStage, nextEnable)
  }

  // Active command snapshot
  val cmdReg      = Reg(GemmCmd(cfg))
  cmdReg.curM.init(0)
  cmdReg.curN.init(0)
  cmdReg.curChunksK.init(0)
  cmdReg.curLastMask.init(0)
  cmdReg.seedFromAcc.init(False)
  cmdReg.emitOut.init(False)

  val curNGrpsReg = Reg(UInt(log2Up(maxNGrps + 1) bits)) init (0)
  val totalGroups = Reg(UInt(log2Up((cfg.maxTileM * maxNGrps) + 1) bits)) init (0)

  // Issue counters
  val rowCnt      = Reg(UInt(rowW bits)) init (0)
  val nGrpCnt     = Reg(UInt(nGrpW bits)) init (0)
  val kCnt        = Reg(UInt(kChunkW bits)) init (0)
  val wGrpBase    = Reg(UInt(wAddrW bits)) init (0)
  val aSlotBase   = Reg(UInt(slotW bits)) init (0)

  // Output FIFO + slot-reservation counter to guarantee zero overflow without stalling DSP stages
  val outFifo          = StreamFifo(GemmOutGroup(accType, macN), depth = fifoDepth)
  val inFlightLastK    = Reg(UInt(log2Up(fifoDepth + 1) bits)) init (0)
  val pendingOutGroups = Reg(UInt(log2Up(fifoDepth + 1) bits)) init (0)

  // Completion tracking at StageAcc
  val accDoneGroups = Reg(UInt(log2Up((cfg.maxTileM * maxNGrps) + 1) bits)) init (0)

  // Stage 0 defaults
  val s0Fire = Bool()
  s0Fire := False
  val s0IsFirstK = kCnt === 0
  val s0IsLastK  = kCnt === (cmdReg.curChunksK - 1).resized
  val s0Slot     = (aSlotBase + nGrpCnt.resize(slotW)).resize(slotW)
  val s0WAddr    = (wGrpBase + kCnt.resize(wAddrW)).resize(wAddrW)

  val nGrpOffset = (nGrpCnt.resize(log2Up(cfg.maxTileN + macN + 1)) * U(macN)).resize(log2Up(cfg.maxTileN + 1))
  val nRem       = (cmdReg.curN - nGrpOffset).resize(log2Up(cfg.maxTileN + 1))
  val s0ValidCols = Mux(nRem >= U(macN), U(macN, log2Up(macN + 1) bits), nRem.resize(log2Up(macN + 1)))

  io.aPort.valid  := s0Fire
  io.aPort.row    := rowCnt
  io.aPort.kChunk := kCnt
  io.wPort.valid  := s0Fire
  io.wPort.addr   := s0WAddr

  // Stage 1: 1-cycle synchronous SRAM read output + last-chunk masking + DspMul(latency = 1)
  val s1Valid     = RegNext(s0Fire, init = False)
  val s1IsFirstK  = RegNextWhen(s0IsFirstK, s0Fire, init = False)
  val s1IsLastK   = RegNextWhen(s0IsLastK, s0Fire, init = False)
  val s1Slot      = RegNextWhen(s0Slot, s0Fire, init = U(0, slotW bits))
  val s1ValidCols = RegNextWhen(s0ValidCols, s0Fire, init = U(0, log2Up(macN + 1) bits))

  val zeroElem = dataType().getZero
  val aMasked  = Vec(dataType, macK)
  val wMasked  = Vec(Vec(dataType, macK), macN)
  for (k <- 0 until macK) {
    val laneKeep = !s1IsLastK || cmdReg.curLastMask(k)
    aMasked(k) := Mux(laneKeep, io.aPort.data(k), zeroElem)
    for (n <- 0 until macN) {
      wMasked(n)(k) := Mux(laneKeep, io.wPort.data(n)(k), zeroElem)
    }
  }

  // Stage 2: macN x macK multipliers (1-cycle latency)
  val s2Valid     = RegNext(s1Valid, init = False)
  val s2IsFirstK  = RegNextWhen(s1IsFirstK, s1Valid, init = False)
  val s2IsLastK   = RegNextWhen(s1IsLastK, s1Valid, init = False)
  val s2Slot      = RegNextWhen(s1Slot, s1Valid, init = U(0, slotW bits))
  val s2ValidCols = RegNextWhen(s1ValidCols, s1Valid, init = U(0, log2Up(macN + 1) bits))

  val multRegs = Seq.fill(macN)(Vec(accType, macK))
  for (n <- 0 until macN; k <- 0 until macK) {
    multRegs(n)(k) := DspMul(
      a = aMasked(k),
      b = wMasked(n)(k),
      enable = True,
      accType = accType,
      latency = 1,
      dspConfig = cfg.dspConfig
    )
  }

  // Stage 2 -> StageAcc: pipelined adder trees (treeLat cycles)
  val treeOutputs = for (n <- 0 until macN) yield buildAdderTree(multRegs(n), s2Valid)

  // StagePreAcc sits 1 cycle before StageAcc so accMem.readSync aligns with StageAcc for any treeLat >= 0.
  val preAccValid = if (treeLat == 0) s1Valid else Delay(s2Valid, treeLat - 1, init = False)
  val preAccFirst = if (treeLat == 0) s1IsFirstK else Delay(s2IsFirstK, treeLat - 1, init = False)
  val preAccSlot  = if (treeLat == 0) s1Slot else Delay(s2Slot, treeLat - 1, init = U(0, slotW bits))

  // StageAcc signals (aligned with treeOutputs)
  val accValid     = Delay(s2Valid, treeLat, init = False)
  val accIsFirstK  = Delay(s2IsFirstK, treeLat, init = False)
  val accIsLastK   = Delay(s2IsLastK, treeLat, init = False)
  val accSlot      = Delay(s2Slot, treeLat, init = U(0, slotW bits))
  val accValidCols = Delay(s2ValidCols, treeLat, init = U(0, log2Up(macN + 1) bits))

  // Partial-sum BRAM for multi-K-tile accumulation (`seedFromAcc` / `!emitOut`)
  val accMem = Mem(Vec(accType, macN), cfg.maxTileM * maxNGrps)
  val accMemRd = accMem.readSync(preAccSlot, enable = preAccValid && preAccFirst && cmdReg.seedFromAcc)

  val curAcc  = Vec(Reg(accType), macN)
  val zeroAcc = accType().getZero
  curAcc.foreach(r => r.init(zeroAcc))

  val nextAcc = Vec(accType, macN)
  for (n <- 0 until macN) {
    val seedVal = Mux(cmdReg.seedFromAcc, accMemRd(n), zeroAcc)
    val baseVal = Mux(accIsFirstK, seedVal, curAcc(n))
    nextAcc(n) := addAcc(baseVal, treeOutputs(n))
  }

  val outPush = accValid && accIsLastK && cmdReg.emitOut
  val outPop  = outFifo.io.push.fire // pushed unconditionally when outPush is true

  outFifo.io.push.valid             := outPush
  outFifo.io.push.payload.data      := nextAcc
  outFifo.io.push.payload.validCols := accValidCols

  when(accValid) {
    curAcc := nextAcc
    when(accIsLastK) {
      accDoneGroups := accDoneGroups + 1
      when(!cmdReg.emitOut) {
        accMem.write(accSlot, nextAcc)
      }
    }
  }

  // Up/down in-flight reservation counter for outFifo, plus strict pop-drained counter for stateDrain
  val s0PushesOut = s0Fire && s0IsLastK && cmdReg.emitOut
  switch(s0PushesOut ## outPop) {
    is(B"10") { inFlightLastK := inFlightLastK + 1 }
    is(B"01") { inFlightLastK := inFlightLastK - 1 }
    default   {} // 00 or 11: net change = 0
  }
  switch(outPop ## outFifo.io.pop.fire) {
    is(B"10") { pendingOutGroups := pendingOutGroups + 1 }
    is(B"01") { pendingOutGroups := pendingOutGroups - 1 }
    default   {}
  }

  // Output serializer: macN -> outLanes (skips padding columns >= curN)
  val outSubIdx = Reg(UInt(log2Up((macN max 2)) bits)) init (0)
  outFifo.io.pop.ready := False
  io.out.valid         := outFifo.io.pop.valid
  for (l <- 0 until outLanes) {
    val laneIdx = (outSubIdx +^ U(l)).resize(log2Up(macN + 1))
    val inRange = laneIdx < outFifo.io.pop.payload.validCols
    val selIdx  = laneIdx.resize(log2Up(macN max 2))
    val selElem = if (macN == 1) outFifo.io.pop.payload.data(0) else outFifo.io.pop.payload.data(selIdx)
    io.out.payload(l) := Mux(inRange, selElem, zeroAcc)
  }
  when(io.out.fire) {
    val nextSub = (outSubIdx +^ U(outLanes)).resize(log2Up(macN + 1))
    when(nextSub >= outFifo.io.pop.payload.validCols) {
      outSubIdx := 0
      outFifo.io.pop.ready := True
    } otherwise {
      outSubIdx := nextSub.resized
    }
  }

  // Control FSM
  val donePulse = RegInit(False)
  donePulse := False
  io.done := donePulse

  val cmdReady = Bool()
  cmdReady := False
  io.cmd.ready := cmdReady
  io.busy := !cmdReady

  val fsm = new StateMachine {
    val stateIdle: State = new State with EntryPoint {
      whenIsActive {
        cmdReady := True
        when(io.cmd.fire) {
          if (!GenerationFlags.formal) {
            assert(io.cmd.payload.curM >= 1 && io.cmd.payload.curN >= 1 && io.cmd.payload.curChunksK >= 1,
              "GemmEngine: curM, curN, and curChunksK must all be >= 1")
          }
          val nGrpsInit = ((io.cmd.payload.curN +^ U(macN - 1)) / U(macN)).resize(log2Up(maxNGrps + 1))
          cmdReg        := io.cmd.payload
          curNGrpsReg   := nGrpsInit
          totalGroups   := (io.cmd.payload.curM * nGrpsInit).resized
          rowCnt        := 0
          nGrpCnt       := 0
          kCnt          := 0
          wGrpBase      := 0
          aSlotBase     := 0
          accDoneGroups    := 0
          inFlightLastK    := 0
          pendingOutGroups := 0
          outSubIdx        := 0
          goto(stateIssue)
        }
      }
    }

    val stateIssue: State = new State {
      whenIsActive {
        val fifoHasSpace = !cmdReg.emitOut || !s0IsLastK || (outFifo.io.availability > inFlightLastK.resized)
        when(fifoHasSpace) {
          s0Fire := True
          when(s0IsLastK) {
            kCnt := 0
            when(nGrpCnt === (curNGrpsReg - 1).resized) {
              nGrpCnt   := 0
              wGrpBase  := 0
              when(rowCnt === (cmdReg.curM - 1).resized) {
                goto(stateDrain)
              } otherwise {
                rowCnt    := rowCnt + 1
                aSlotBase := (aSlotBase + curNGrpsReg.resize(slotW)).resize(slotW)
              }
            } otherwise {
              nGrpCnt  := nGrpCnt + 1
              wGrpBase := (wGrpBase + cmdReg.curChunksK.resize(wAddrW)).resize(wAddrW)
            }
          } otherwise {
            kCnt := kCnt + 1
          }
        }
      }
    }

    val stateDrain: State = new State {
      whenIsActive {
        val accFinished = accDoneGroups === totalGroups
        val outFinished = !cmdReg.emitOut || (pendingOutGroups === 0 && inFlightLastK === 0)
        when(accFinished && outFinished) {
          donePulse := True
          goto(stateIdle)
        }
      }
    }
  }
}
