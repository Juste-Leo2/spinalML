// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._

/** Elaboration-time bounds for [[AddrGen2D]]. */
case class AddrGen2DConfig(
  maxHIn: Int = 64,
  maxWIn: Int = 64,
  maxHOut: Int = 64,
  maxWOut: Int = 64,
  maxCChunks: Int = 64,
  maxKernelH: Int = 7,
  maxKernelW: Int = 7,
  maxStrideH: Int = 4,
  maxStrideW: Int = 4,
  maxPadTop: Int = 4,
  maxPadLeft: Int = 4,
  maxMemDepth: Int = 4096
) {
  val hInW: Int     = log2Up(maxHIn + 1)
  val wInW: Int     = log2Up(maxWIn + 1)
  val hOutW: Int    = log2Up(maxHOut + 1)
  val wOutW: Int    = log2Up(maxWOut + 1)
  val cChunkW: Int  = log2Up(maxCChunks + 1)
  val kHW: Int      = log2Up(maxKernelH + 1)
  val kWW: Int      = log2Up(maxKernelW + 1)
  val strideHW: Int = log2Up(maxStrideH + 1)
  val strideWW: Int = log2Up(maxStrideW + 1)
  val padTW: Int    = log2Up(maxPadTop + 1)
  val padLW: Int    = log2Up(maxPadLeft + 1)
  val memAddrW: Int = log2Up(maxMemDepth max 2)
  val rowWordsW: Int = log2Up((maxWIn * maxCChunks) + 1)
}

/**
 * Runtime tensor geometry descriptor latched on `cmdStart` (e.g. `GemmEngine.io.cmd.fire`).
 *
 * Unifies `Linear` (`isLinear = True`), `Conv1D` (`hIn = 1, kH = 1, padTop = 0`),
 * and `Conv2D` (`(y_out, x_out, ky, kx, cChunk)`) on one shared `SRAM_A`.
 */
case class AddrGen2DCmd(cfg: AddrGen2DConfig) extends Bundle {
  val isLinear    = Bool()
  val baseAddr    = UInt(cfg.memAddrW bits)
  val hIn         = UInt(cfg.hInW bits)
  val wIn         = UInt(cfg.wInW bits)
  val wOut        = UInt(cfg.wOutW bits)
  val cChunks     = UInt(cfg.cChunkW bits)
  val wordsPerRow = UInt(cfg.rowWordsW bits) // Precomputed wIn * cChunks
  val kH          = UInt(cfg.kHW bits)
  val kW          = UInt(cfg.kWW bits)
  val strideH     = UInt(cfg.strideHW bits)
  val strideW     = UInt(cfg.strideWW bits)
  val padTop      = UInt(cfg.padTW bits)
  val padLeft     = UInt(cfg.padLW bits)
  val yOutStart   = UInt(cfg.hOutW bits)
  val xOutStart   = UInt(cfg.wOutW bits)
  val cStart      = UInt(cfg.cChunkW bits)
  val kxStart     = UInt(cfg.kWW bits)
  val kyStart     = UInt(cfg.kHW bits)
  val kStart      = UInt(cfg.cChunkW + cfg.kWW + cfg.kHW bits) // flattened kChunk base for multi-K Linear/Conv2D tiling
}

/**
 * Division-free and multiplier-free (on the read path) zero-copy Im2Col / Linear
 * address translator between [[GemmEngine.io.aPort]] and synchronous 1-cycle `SRAM_A`.
 *
 * Precomputes stride/start offsets on `cmdStart` (1+ cycle before first read) and
 * tracks `(y_out, x_out)` and `(ky, kx, cChunk)` plus their modular SRAM address
 * accumulators incrementally using adders only on every `aPort.valid` beat.
 */
case class AddrGen2D[T <: Data](
  dataType: HardType[T],
  gemmCfg: GemmEngineConfig,
  addrCfg: AddrGen2DConfig
) extends Component {

  val io = new Bundle {
    val cmdStart   = in(Bool())
    val cmd        = in(AddrGen2DCmd(addrCfg))
    val setupReady = out(Bool())
    val aPort      = slave(GemmAReadPort(dataType, gemmCfg))
    val memAddr    = out(UInt(addrCfg.memAddrW bits))
    val memEn      = out(Bool())
    val memData    = in(Vec(dataType, gemmCfg.macK))
  }

  private val rowW   = log2Up(gemmCfg.maxTileM max 2)
  private val addrW  = addrCfg.memAddrW
  private val coordW = (addrCfg.hOutW + addrCfg.strideHW + 2) max (addrCfg.wOutW + addrCfg.strideWW + 2) max 10

  val cmdReg = Reg(AddrGen2DCmd(addrCfg))
  cmdReg.isLinear.init(True)
  cmdReg.baseAddr.init(0)
  cmdReg.hIn.init(1)
  cmdReg.wIn.init(1)
  cmdReg.wOut.init(1)
  cmdReg.cChunks.init(1)
  cmdReg.wordsPerRow.init(1)
  cmdReg.kH.init(1)
  cmdReg.kW.init(1)
  cmdReg.strideH.init(1)
  cmdReg.strideW.init(1)
  cmdReg.padTop.init(0)
  cmdReg.padLeft.init(0)
  cmdReg.yOutStart.init(0)
  cmdReg.xOutStart.init(0)
  cmdReg.cStart.init(0)
  cmdReg.kxStart.init(0)
  cmdReg.kyStart.init(0)
  cmdReg.kStart.init(0)

  val active      = RegInit(False)
  val setupStep   = Reg(UInt(4 bits)) init (0)
  io.setupReady  := (setupStep === 0)
  val latchedRow  = Reg(UInt(rowW bits)) init (0)
  val xOutReg     = Reg(UInt(addrCfg.wOutW bits)) init (0)
  val yOutReg     = Reg(UInt(addrCfg.hOutW bits)) init (0)
  val nextXOutReg = Reg(UInt(addrCfg.wOutW bits)) init (0)
  val nextYOutReg = Reg(UInt(addrCfg.hOutW bits)) init (0)

  // Precomputed signed input base coordinates:
  //   yBaseSigned = yOut * strideH - padTop
  //   xBaseSigned = xOut * strideW - padLeft
  val yBaseSignedReg     = Reg(SInt(coordW bits)) init (0)
  val xBaseSignedReg     = Reg(SInt(coordW bits)) init (0)
  val nextYBaseSignedReg = Reg(SInt(coordW bits)) init (0)
  val nextXBaseSignedReg = Reg(SInt(coordW bits)) init (0)
  val negPadLeftReg      = Reg(SInt(coordW bits)) init (0)

  // Precomputed modular address steps (all arithmetic in addrW bits; wraps cancel when !convOob)
  val strideHWordsReg  = Reg(UInt(addrW bits)) init (0) // strideH * wordsPerRow
  val strideWChunksReg = Reg(UInt(addrW bits)) init (0) // strideW * cChunks
  val padLeftAddrReg   = Reg(UInt(addrW bits)) init (0) // (-padLeft * cChunks) mod 2^addrW
  val kyStartAddrReg   = Reg(UInt(addrW bits)) init (0) // kyStart * wordsPerRow
  val kStartOffReg     = Reg(UInt(addrW bits)) init (0) // kyStart * wordsPerRow + kxStart * cChunks + cStart

  // Running Conv2D address accumulators (zero multipliers on critical path)
  val yBaseAddrReg      = Reg(UInt(addrW bits)) init (0) // baseAddr + (yOut*strideH - padTop)*wordsPerRow
  val xBaseAddrReg      = Reg(UInt(addrW bits)) init (0) // (xOut*strideW - padLeft)*cChunks
  val xyBaseAddrReg     = Reg(UInt(addrW bits)) init (0) // yBaseAddrReg + xBaseAddrReg
  val nextYBaseAddrReg  = Reg(UInt(addrW bits)) init (0)
  val nextXBaseAddrReg  = Reg(UInt(addrW bits)) init (0)
  val nextXyBaseAddrReg = Reg(UInt(addrW bits)) init (0)

  val cCntReg      = Reg(UInt(addrCfg.cChunkW bits)) init (0)
  val kxCntReg     = Reg(UInt(addrCfg.kWW bits)) init (0)
  val kyCntReg     = Reg(UInt(addrCfg.kHW bits)) init (0)
  val kyOffAddrReg = Reg(UInt(addrW bits)) init (0) // ky * wordsPerRow
  val kAddrOffReg  = Reg(UInt(addrW bits)) init (0) // ky * wordsPerRow + kx * cChunks + cChunk

  // Running Linear address accumulator: baseAddr + kStart + row * cChunks
  val linRowAddrReg     = Reg(UInt(addrW bits)) init (0)
  val nextLinRowAddrReg = Reg(UInt(addrW bits)) init (0)

  // Effective row & tap state (GemmEngine advances row monotonically by +1, so LSB XOR == !=)
  val isNextRow = active && (io.aPort.row(0) =/= latchedRow(0))
  val kIsZero   = io.aPort.kChunk === 0

  val effX           = Mux(isNextRow, nextXOutReg, xOutReg)
  val effY           = Mux(isNextRow, nextYOutReg, yOutReg)
  val effXBaseSigned = Mux(isNextRow, nextXBaseSignedReg, xBaseSignedReg)
  val effYBaseSigned = Mux(isNextRow, nextYBaseSignedReg, yBaseSignedReg)
  val effXBaseAddr   = Mux(isNextRow, nextXBaseAddrReg, xBaseAddrReg)
  val effYBaseAddr   = Mux(isNextRow, nextYBaseAddrReg, yBaseAddrReg)
  val effXyBaseAddr  = Mux(isNextRow, nextXyBaseAddrReg, xyBaseAddrReg)
  val effLinRowAddr  = Mux(isNextRow, nextLinRowAddrReg, linRowAddrReg)

  val effC         = Mux(kIsZero, cmdReg.cStart, cCntReg)
  val effKx        = Mux(kIsZero, cmdReg.kxStart, kxCntReg)
  val effKy        = Mux(kIsZero, cmdReg.kyStart, kyCntReg)
  val effKyOffAddr = Mux(kIsZero, kyStartAddrReg, kyOffAddrReg)
  val effKAddrOff  = Mux(kIsZero, kStartOffReg, kAddrOffReg)

  // Signed 2D input coordinates + OOB padding check (1 adder each)
  val iySigned = (effYBaseSigned + effKy.resize(coordW - 1).intoSInt).resize(coordW)
  val ixSigned = (effXBaseSigned + effKx.resize(coordW - 1).intoSInt).resize(coordW)

  val convOob = (iySigned < 0) ||
    (iySigned >= cmdReg.hIn.resize(coordW - 1).intoSInt) ||
    (ixSigned < 0) ||
    (ixSigned >= cmdReg.wIn.resize(coordW - 1).intoSInt)

  // Single shared addrW-bit adder for both Conv2D (xyBase + kAddrOff) and Linear (linRow + kChunk)
  val baseForAdd = Mux(cmdReg.isLinear, effLinRowAddr, effXyBaseAddr)
  val offForAdd  = Mux(cmdReg.isLinear, io.aPort.kChunk.resize(addrW), effKAddrOff)
  val effOob     = !cmdReg.isLinear && convOob
  val effAddr    = (baseForAdd + offForAdd).resize(addrW)

  io.memAddr := effAddr
  io.memEn   := io.aPort.valid && !effOob

  // 1-cycle aligned padding zero-injection on SRAM output
  val oobDelay = RegNext(effOob, init = False)
  val zeroVec  = Vec(dataType().getZero, gemmCfg.macK)
  io.aPort.data := Mux(oobDelay, zeroVec, io.memData)

  // Shared next-(x, y) advance logic reused by both steady-state aPort.valid and final setup step.
  def updateNextXY(
    curX: UInt,
    curY: UInt,
    curXS: SInt,
    curYS: SInt,
    curXAddr: UInt,
    curYAddr: UInt
  ): Unit = {
    val xNextStep = (curX +^ U(1)).resize(addrCfg.wOutW + 1)
    val wrapX     = xNextStep >= cmdReg.wOut.resize(addrCfg.wOutW + 1)
    nextXOutReg        := Mux(wrapX, U(0, addrCfg.wOutW bits), xNextStep.resize(addrCfg.wOutW))
    nextYOutReg        := Mux(wrapX, (curY + 1).resize(addrCfg.hOutW), curY)
    nextXBaseSignedReg := Mux(wrapX, negPadLeftReg, (curXS + cmdReg.strideW.resize(coordW - 1).intoSInt).resize(coordW))
    nextYBaseSignedReg := Mux(wrapX, (curYS + cmdReg.strideH.resize(coordW - 1).intoSInt).resize(coordW), curYS)
    val nxAddr = Mux(wrapX, padLeftAddrReg, (curXAddr + strideWChunksReg).resize(addrW))
    val nyAddr = Mux(wrapX, (curYAddr + strideHWordsReg).resize(addrW), curYAddr)
    nextXBaseAddrReg  := nxAddr
    nextYBaseAddrReg  := nyAddr
    nextXyBaseAddrReg := (nyAddr + nxAddr).resize(addrW)
  }

  // Incremental updates when aPort fires (adders only)
  when(io.aPort.valid) {
    latchedRow     := io.aPort.row
    xOutReg        := effX
    yOutReg        := effY
    xBaseSignedReg := effXBaseSigned
    yBaseSignedReg := effYBaseSigned
    xBaseAddrReg   := effXBaseAddr
    yBaseAddrReg   := effYBaseAddr
    xyBaseAddrReg  := effXyBaseAddr
    linRowAddrReg  := effLinRowAddr

    updateNextXY(effX, effY, effXBaseSigned, effYBaseSigned, effXBaseAddr, effYBaseAddr)
    nextLinRowAddrReg := (effLinRowAddr + cmdReg.cChunks.resize(addrW)).resize(addrW)

    val cNextStep = (effC +^ U(1)).resize(addrCfg.cChunkW + 1)
    val cWrap     = cNextStep >= cmdReg.cChunks.resize(addrCfg.cChunkW + 1)
    val kxNext    = (effKx +^ U(1)).resize(addrCfg.kWW + 1)
    val kxWrap    = kxNext >= cmdReg.kW.resize(addrCfg.kWW + 1)
    val kRowWrap  = cWrap && kxWrap

    val nextKyOff = (effKyOffAddr + cmdReg.wordsPerRow.resize(addrW)).resize(addrW)
    val nextKAddr = (effKAddrOff + 1).resize(addrW)
    cCntReg      := Mux(cWrap, U(0, addrCfg.cChunkW bits), cNextStep.resize(addrCfg.cChunkW))
    kxCntReg     := Mux(!cWrap, effKx, Mux(kxWrap, U(0, addrCfg.kWW bits), kxNext.resize(addrCfg.kWW)))
    kyCntReg     := Mux(!kRowWrap, effKy, (effKy + 1).resize(addrCfg.kHW))
    kAddrOffReg  := Mux(kRowWrap, nextKyOff, nextKAddr)
    kyOffAddrReg := Mux(kRowWrap, nextKyOff, effKyOffAddr)
  }

  // Single shared multiplier for multi-cycle Conv2D cmdStart setup (0 cycles overhead for Linear)
  val mulA = UInt(addrW bits)
  val mulB = UInt(addrW bits)
  mulA := 0; mulB := 0
  val mulRes = (mulA * mulB).resize(addrW)

  switch(setupStep) {
    is(1)  { mulA := cmdReg.strideH.resized;   mulB := cmdReg.wordsPerRow.resized; strideHWordsReg  := mulRes; setupStep := 2 }
    is(2)  { mulA := cmdReg.strideW.resized;   mulB := cmdReg.cChunks.resized;     strideWChunksReg := mulRes; setupStep := 3 }
    is(3)  { mulA := cmdReg.padTop.resized;    mulB := cmdReg.wordsPerRow.resized; yBaseAddrReg     := (cmdReg.baseAddr - mulRes).resize(addrW); setupStep := 4 }
    is(4)  { mulA := cmdReg.padLeft.resized;   mulB := cmdReg.cChunks.resized;     padLeftAddrReg   := (U(0, addrW bits) - mulRes).resize(addrW); setupStep := 5 }
    is(5)  { mulA := cmdReg.yOutStart.resized; mulB := strideHWordsReg;            yBaseAddrReg     := (yBaseAddrReg + mulRes).resize(addrW); setupStep := 6 }
    is(6)  { mulA := cmdReg.xOutStart.resized; mulB := strideWChunksReg;           xBaseAddrReg     := (padLeftAddrReg + mulRes).resize(addrW); setupStep := 7 }
    is(7)  { mulA := cmdReg.kyStart.resized;   mulB := cmdReg.wordsPerRow.resized; kyStartAddrReg   := mulRes; kyOffAddrReg := mulRes; setupStep := 8 }
    is(8) {
      mulA := cmdReg.kxStart.resized
      mulB := cmdReg.cChunks.resized
      val k0Off = (kyStartAddrReg + mulRes + cmdReg.cStart.resize(addrW)).resize(addrW)
      kStartOffReg := k0Off
      kAddrOffReg  := k0Off
      setupStep    := 9
    }
    is(9) {
      mulA := cmdReg.yOutStart.resized
      mulB := cmdReg.strideH.resized
      yBaseSignedReg := (yBaseSignedReg + mulRes.resize(coordW - 1).intoSInt).resize(coordW)
      setupStep      := 10
    }
    is(10) {
      mulA := cmdReg.xOutStart.resized
      mulB := cmdReg.strideW.resized
      xBaseSignedReg := (xBaseSignedReg + mulRes.resize(coordW - 1).intoSInt).resize(coordW)
      xyBaseAddrReg  := (yBaseAddrReg + xBaseAddrReg).resize(addrW)
      setupStep      := 11
    }
    is(11) {
      updateNextXY(xOutReg, yOutReg, xBaseSignedReg, yBaseSignedReg, xBaseAddrReg, yBaseAddrReg)
      setupStep := 0
    }
  }

  // Command init takes precedence on tile start
  when(io.cmdStart) {
    cmdReg     := io.cmd
    active     := True
    latchedRow := 0
    xOutReg    := io.cmd.xOutStart
    yOutReg    := io.cmd.yOutStart

    val negPL = (-(io.cmd.padLeft.resize(coordW - 1).intoSInt)).resize(coordW)
    val negPT = (-(io.cmd.padTop.resize(coordW - 1).intoSInt)).resize(coordW)
    val lin0  = (io.cmd.baseAddr + io.cmd.kStart.resize(addrW)).resize(addrW)

    negPadLeftReg     := negPL
    yBaseSignedReg    := negPT
    xBaseSignedReg    := negPL
    linRowAddrReg     := lin0
    nextLinRowAddrReg := (lin0 + io.cmd.cChunks.resize(addrW)).resize(addrW)
    cCntReg           := io.cmd.cStart
    kxCntReg          := io.cmd.kxStart
    kyCntReg          := io.cmd.kyStart
    setupStep         := Mux(io.cmd.isLinear, U(0, 4 bits), U(1, 4 bits))
  }
}
