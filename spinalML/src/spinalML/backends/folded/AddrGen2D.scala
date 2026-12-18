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
 * Division-free zero-copy Im2Col / Linear address translator between
 * [[GemmEngine.io.aPort]] and synchronous 1-cycle `SRAM_A`.
 *
 * Tracks `(y_out, x_out)` and `(ky, kx, cChunk)` incrementally from the monotonic
 * `(row, kChunk)` sequence issued by [[GemmEngine]], injecting zero activations
 * whenever `(iy, ix)` falls inside padding borders (`iy < 0 || iy >= hIn || ix < 0 || ix >= wIn`).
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

  private val rowW = log2Up(gemmCfg.maxTileM max 2)
  private val coordW = (addrCfg.hOutW + addrCfg.strideHW + 2) max (addrCfg.wOutW + addrCfg.strideWW + 2) max 10

  val cmdReg      = Reg(AddrGen2DCmd(addrCfg))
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

  val cCntReg     = Reg(UInt(addrCfg.cChunkW bits)) init (0)
  val kxCntReg    = Reg(UInt(addrCfg.kWW bits)) init (0)
  val kyCntReg    = Reg(UInt(addrCfg.kHW bits)) init (0)

  // Effective (xOut, yOut) on current cycle (1 mux step when GemmEngine moves to next row)
  val isNextRow = active && (io.aPort.row =/= latchedRow)
  val effX = Mux(isNextRow, nextXOutReg, xOutReg)
  val effY = Mux(isNextRow, nextYOutReg, yOutReg)

  // Effective (cChunk, kx, ky): kChunk === 0 cleanly restarts kernel tap at (cStart, kxStart, kyStart)
  val kIsZero = io.aPort.kChunk === 0
  val effC    = Mux(kIsZero, cmdReg.cStart, cCntReg)
  val effKx   = Mux(kIsZero, cmdReg.kxStart, kxCntReg)
  val effKy   = Mux(kIsZero, cmdReg.kyStart, kyCntReg)

  // Signed 2D input coordinates + OOB padding check
  val iySigned = ((effY * cmdReg.strideH).resize(coordW).intoSInt +
    effKy.resize(coordW).intoSInt -
    cmdReg.padTop.resize(coordW).intoSInt)
  val ixSigned = ((effX * cmdReg.strideW).resize(coordW).intoSInt +
    effKx.resize(coordW).intoSInt -
    cmdReg.padLeft.resize(coordW).intoSInt)

  val convOob = (iySigned < 0) ||
    (iySigned >= cmdReg.hIn.resize(coordW).intoSInt) ||
    (ixSigned < 0) ||
    (ixSigned >= cmdReg.wIn.resize(coordW).intoSInt)

  val iyClamped = iySigned.asUInt.resize(addrCfg.hInW)
  val ixClamped = ixSigned.asUInt.resize(addrCfg.wInW)

  val convAddr = (cmdReg.baseAddr +
    (iyClamped * cmdReg.wordsPerRow).resize(addrCfg.memAddrW) +
    (ixClamped * cmdReg.cChunks).resize(addrCfg.memAddrW) +
    effC.resize(addrCfg.memAddrW)).resize(addrCfg.memAddrW)

  val linearAddr = (cmdReg.baseAddr +
    (io.aPort.row * cmdReg.cChunks).resize(addrCfg.memAddrW) +
    (io.aPort.kChunk + cmdReg.kStart).resize(addrCfg.memAddrW)).resize(addrCfg.memAddrW)

  val effOob  = !cmdReg.isLinear && convOob
  val effAddr = Mux(cmdReg.isLinear, linearAddr, convAddr)

  io.memAddr := effAddr
  io.memEn   := io.aPort.valid && !effOob

  // 1-cycle aligned padding zero-injection on SRAM output
  val oobDelay = RegNext(effOob, init = False)
  val zeroVec  = Vec(dataType().getZero, gemmCfg.macK)
  io.aPort.data := Mux(oobDelay, zeroVec, io.memData)

  // Incremental updates when aPort fires
  when(io.aPort.valid) {
    latchedRow := io.aPort.row
    xOutReg    := effX
    yOutReg    := effY

    val xNextStep = (effX +^ U(1)).resize(addrCfg.wOutW + 1)
    val wrapX     = xNextStep >= cmdReg.wOut.resize(addrCfg.wOutW + 1)
    nextXOutReg := Mux(wrapX, U(0, addrCfg.wOutW bits), xNextStep.resize(addrCfg.wOutW))
    nextYOutReg := Mux(wrapX, (effY + 1).resize(addrCfg.hOutW), effY)

    val cNextStep = (effC +^ U(1)).resize(addrCfg.cChunkW + 1)
    val cWrap     = cNextStep >= cmdReg.cChunks.resize(addrCfg.cChunkW + 1)
    val kxNext    = (effKx +^ U(1)).resize(addrCfg.kWW + 1)
    val kxWrap    = kxNext >= cmdReg.kW.resize(addrCfg.kWW + 1)

    cCntReg  := Mux(cWrap, U(0, addrCfg.cChunkW bits), cNextStep.resize(addrCfg.cChunkW))
    kxCntReg := Mux(!cWrap, effKx, Mux(kxWrap, U(0, addrCfg.kWW bits), kxNext.resize(addrCfg.kWW)))
    kyCntReg := Mux(!cWrap || !kxWrap, effKy, (effKy + 1).resize(addrCfg.kHW))
  }

  // Command init takes precedence on tile start (always 1+ cycle before first aPort.valid)
  when(io.cmdStart) {
    cmdReg     := io.cmd
    active     := True
    latchedRow := 0
    xOutReg    := io.cmd.xOutStart
    yOutReg    := io.cmd.yOutStart

    val x0Next = (io.cmd.xOutStart +^ U(1)).resize(addrCfg.wOutW + 1)
    val wrap0  = x0Next >= io.cmd.wOut.resize(addrCfg.wOutW + 1)
    nextXOutReg := Mux(wrap0, U(0, addrCfg.wOutW bits), x0Next.resize(addrCfg.wOutW))
    nextYOutReg := Mux(wrap0, (io.cmd.yOutStart + 1).resize(addrCfg.hOutW), io.cmd.yOutStart)

    cCntReg  := io.cmd.cStart
    kxCntReg := io.cmd.kxStart
    kyCntReg := io.cmd.kyStart
  }
}
