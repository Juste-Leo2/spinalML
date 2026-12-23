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
    val cmdStart = in(Bool())
    val cmd      = in(AddrGen2DCmd(addrCfg))
    val aPort    = slave(GemmAReadPort(dataType, gemmCfg))
    val memAddr  = out(UInt(addrCfg.memAddrW bits))
    val memEn    = out(Bool())
    val memData  = in(Vec(dataType, gemmCfg.macK))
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

  // Multiplier-free address calculation: compute candidate sums in parallel with isNextRow/kIsZero mux selects
  val convSumCurCur   = (xyBaseAddrReg + kAddrOffReg).resize(addrW)
  val convSumCurZero  = (xyBaseAddrReg + kStartOffReg).resize(addrW)
  val convSumNextCur  = (nextXyBaseAddrReg + kAddrOffReg).resize(addrW)
  val convSumNextZero = (nextXyBaseAddrReg + kStartOffReg).resize(addrW)
  val convAddr = Mux(
    isNextRow,
    Mux(kIsZero, convSumNextZero, convSumNextCur),
    Mux(kIsZero, convSumCurZero, convSumCurCur)
  )
  val linSumCur  = (linRowAddrReg + io.aPort.kChunk.resize(addrW)).resize(addrW)
  val linSumNext = (nextLinRowAddrReg + io.aPort.kChunk.resize(addrW)).resize(addrW)
  val linearAddr = Mux(isNextRow, linSumNext, linSumCur)

  val effOob  = !cmdReg.isLinear && convOob
  val effAddr = Mux(cmdReg.isLinear, linearAddr, convAddr)

  io.memAddr := effAddr
  io.memEn   := io.aPort.valid && !effOob

  // 1-cycle aligned padding zero-injection on SRAM output
  val oobDelay = RegNext(effOob, init = False)
  val zeroVec  = Vec(dataType().getZero, gemmCfg.macK)
  io.aPort.data := Mux(oobDelay, zeroVec, io.memData)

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

    val xNextStep = (effX +^ U(1)).resize(addrCfg.wOutW + 1)
    val wrapX     = xNextStep >= cmdReg.wOut.resize(addrCfg.wOutW + 1)

    nextXOutReg        := Mux(wrapX, U(0, addrCfg.wOutW bits), xNextStep.resize(addrCfg.wOutW))
    nextYOutReg        := Mux(wrapX, (effY + 1).resize(addrCfg.hOutW), effY)
    nextXBaseSignedReg := Mux(wrapX, negPadLeftReg, (effXBaseSigned + cmdReg.strideW.resize(coordW - 1).intoSInt).resize(coordW))
    nextYBaseSignedReg := Mux(wrapX, (effYBaseSigned + cmdReg.strideH.resize(coordW - 1).intoSInt).resize(coordW), effYBaseSigned)

    val nxAddr = Mux(wrapX, padLeftAddrReg, (effXBaseAddr + strideWChunksReg).resize(addrW))
    val nyAddr = Mux(wrapX, (effYBaseAddr + strideHWordsReg).resize(addrW), effYBaseAddr)
    nextXBaseAddrReg  := nxAddr
    nextYBaseAddrReg  := nyAddr
    nextXyBaseAddrReg := (nyAddr + nxAddr).resize(addrW)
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

  // Command init takes precedence on tile start (always 1+ cycle before first aPort.valid)
  when(io.cmdStart) {
    cmdReg     := io.cmd
    active     := True
    latchedRow := 0
    xOutReg    := io.cmd.xOutStart
    yOutReg    := io.cmd.yOutStart

    val sH  = io.cmd.strideH
    val sW  = io.cmd.strideW
    val cc  = io.cmd.cChunks
    val wpr = io.cmd.wordsPerRow

    val negPL     = (-(io.cmd.padLeft.resize(coordW - 1).intoSInt)).resize(coordW)
    val negPT     = (-(io.cmd.padTop.resize(coordW - 1).intoSInt)).resize(coordW)
    val y0S       = ((io.cmd.yOutStart * sH).resize(coordW - 1).intoSInt + negPT).resize(coordW)
    val x0S       = ((io.cmd.xOutStart * sW).resize(coordW - 1).intoSInt + negPL).resize(coordW)
    val sHWords   = (sH * wpr).resize(addrW)
    val sWChunks  = (sW * cc).resize(addrW)
    val negPLAddr = (U(0, addrW bits) - (io.cmd.padLeft * cc).resize(addrW)).resize(addrW)
    val y0Addr    = (io.cmd.baseAddr + (y0S.resize(addrW).asUInt * wpr.resize(addrW)).resize(addrW)).resize(addrW)
    val x0Addr    = (x0S.resize(addrW).asUInt * cc.resize(addrW)).resize(addrW)
    val ky0Addr   = (io.cmd.kyStart * wpr).resize(addrW)
    val kr0Addr   = ((io.cmd.kxStart * cc).resize(addrW) + io.cmd.cStart.resize(addrW)).resize(addrW)
    val k0Off     = (ky0Addr + kr0Addr).resize(addrW)
    val lin0      = (io.cmd.baseAddr + io.cmd.kStart.resize(addrW)).resize(addrW)

    negPadLeftReg     := negPL
    yBaseSignedReg    := y0S
    xBaseSignedReg    := x0S
    strideHWordsReg   := sHWords
    strideWChunksReg  := sWChunks
    padLeftAddrReg    := negPLAddr
    kyStartAddrReg    := ky0Addr
    kStartOffReg      := k0Off
    yBaseAddrReg      := y0Addr
    xBaseAddrReg      := x0Addr
    xyBaseAddrReg     := (y0Addr + x0Addr).resize(addrW)
    linRowAddrReg     := lin0
    nextLinRowAddrReg := (lin0 + cc.resize(addrW)).resize(addrW)

    val x0Next = (io.cmd.xOutStart +^ U(1)).resize(addrCfg.wOutW + 1)
    val wrap0  = x0Next >= io.cmd.wOut.resize(addrCfg.wOutW + 1)
    nextXOutReg        := Mux(wrap0, U(0, addrCfg.wOutW bits), x0Next.resize(addrCfg.wOutW))
    nextYOutReg        := Mux(wrap0, (io.cmd.yOutStart + 1).resize(addrCfg.hOutW), io.cmd.yOutStart)
    nextXBaseSignedReg := Mux(wrap0, negPL, (x0S + sW.resize(coordW - 1).intoSInt).resize(coordW))
    nextYBaseSignedReg := Mux(wrap0, (y0S + sH.resize(coordW - 1).intoSInt).resize(coordW), y0S)

    val nx0 = Mux(wrap0, negPLAddr, (x0Addr + sWChunks).resize(addrW))
    val ny0 = Mux(wrap0, (y0Addr + sHWords).resize(addrW), y0Addr)
    nextXBaseAddrReg  := nx0
    nextYBaseAddrReg  := ny0
    nextXyBaseAddrReg := (ny0 + nx0).resize(addrW)

    cCntReg      := io.cmd.cStart
    kxCntReg     := io.cmd.kxStart
    kyCntReg     := io.cmd.kyStart
    kyOffAddrReg := ky0Addr
    kAddrOffReg  := k0Off
  }
}
