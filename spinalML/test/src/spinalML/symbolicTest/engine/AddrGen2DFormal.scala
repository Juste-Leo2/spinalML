// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinalML.dtypes.I8
import spinalML.engine.{AddrGen2D, AddrGen2DConfig, GemmEngineConfig}

/**
 * Formal verification of [[AddrGen2D]]:
 * - Memory reads never exceed `maxMemDepth` when `memEn` is active.
 * - `memEn` suppresses reads whenever 2D coordinates lie in padding borders (`effOob`).
 * - `aPort.data` applies zero-padding 1 cycle after an out-of-bounds read, and forwards
 *   `memData` cleanly 1 cycle after an in-bounds read.
 */
class AddrGen2DFormal extends Component {
  val gemmCfg = GemmEngineConfig(macN = 2, macK = 2, outLanes = 1, maxTileM = 4, maxTileN = 4, maxTileK = 8)
  val addrCfg = AddrGen2DConfig(
    maxHIn = 4, maxWIn = 4, maxHOut = 4, maxWOut = 4,
    maxCChunks = 2, maxKernelH = 3, maxKernelW = 3,
    maxStrideH = 2, maxStrideW = 2, maxPadTop = 2, maxPadLeft = 2,
    maxMemDepth = 48
  )
  val dut = FormalDut(AddrGen2D(I8(), gemmCfg, addrCfg))

  anyseq(dut.io.cmdStart)
  anyseq(dut.io.cmd)
  anyseq(dut.io.aPort.valid)
  anyseq(dut.io.aPort.row)
  anyseq(dut.io.aPort.kChunk)
  anyseq(dut.io.memData)

  val active   = dut.active.pull()
  val effOob   = dut.effOob.pull()
  val oobDelay = dut.oobDelay.pull()

  assumeInitial(clockDomain.isResetActive)

  // Well-formed runtime command bounds matching FoldedPlanner guarantees
  when(dut.io.cmdStart) {
    assume(dut.io.cmd.baseAddr <= 8)
    assume(dut.io.cmd.hIn >= 1 && dut.io.cmd.hIn <= 4)
    assume(dut.io.cmd.wIn >= 1 && dut.io.cmd.wIn <= 4)
    assume(dut.io.cmd.wOut >= 1 && dut.io.cmd.wOut <= 4)
    assume(dut.io.cmd.cChunks >= 1 && dut.io.cmd.cChunks <= 2)
    assume(dut.io.cmd.wordsPerRow === (dut.io.cmd.wIn * dut.io.cmd.cChunks).resized)
    assume(dut.io.cmd.kH >= 1 && dut.io.cmd.kH <= 3)
    assume(dut.io.cmd.kW >= 1 && dut.io.cmd.kW <= 3)
    assume(dut.io.cmd.strideH >= 1 && dut.io.cmd.strideH <= 2)
    assume(dut.io.cmd.strideW >= 1 && dut.io.cmd.strideW <= 2)
    assume(dut.io.cmd.padTop <= 2 && dut.io.cmd.padLeft <= 2)
    assume(dut.io.cmd.yOutStart === 0 && dut.io.cmd.xOutStart < dut.io.cmd.wOut)
    assume(dut.io.cmd.cStart < dut.io.cmd.cChunks)
    assume(dut.io.cmd.kxStart < dut.io.cmd.kW)
    assume(dut.io.cmd.kyStart < dut.io.cmd.kH)
    assume(dut.io.cmd.kStart <= 8)
    assume(!dut.io.aPort.valid) // cmdStart arrives before tile reads start
  }
  when(!dut.io.setupReady) {
    assume(!dut.io.cmdStart)
    assume(!dut.io.aPort.valid)
  }
  when(!active && !dut.io.cmdStart) {
    assume(!dut.io.aPort.valid)
  }
  // GemmEngine emits monotonic row & bounded kChunk steps within a tile
  when(active && dut.io.setupReady && dut.io.aPort.valid) {
    assume(dut.io.aPort.row === dut.latchedRow.pull() || dut.io.aPort.row === (dut.latchedRow.pull() + 1).resized)
    assume(dut.kyCntReg.pull() < dut.cmdReg.kH.pull())
  }

  // 1. Padding suppression & address range safety
  when(dut.io.memEn) {
    assert(dut.io.aPort.valid)
    assert(!effOob)
    assert(dut.io.memAddr.resize(7 bits) < addrCfg.maxMemDepth)
  }
  when(!dut.io.aPort.valid || effOob) {
    assert(!dut.io.memEn)
  }

  // 2. 1-cycle zero-injection / SRAM data alignment
  when(pastValid() && past(dut.io.aPort.valid)) {
    when(past(effOob)) {
      assert(oobDelay)
      assert(dut.io.aPort.data(0) === 0 && dut.io.aPort.data(1) === 0)
    } otherwise {
      assert(!oobDelay)
      assert(dut.io.aPort.data === dut.io.memData)
    }
  }

  // Reachability: both padded OOB access and valid SRAM read can occur after cmdStart
  cover(active && dut.io.setupReady && dut.io.aPort.valid && effOob)
  cover(active && dut.io.setupReady && dut.io.memEn)
}

object AddrGen2DFormal {
  def main(args: Array[String]): Unit = {
    FormalConfig
      .withSymbiYosys
      .withBMC(16)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
      .doVerify(new AddrGen2DFormal, "addr_gen_2d_formal")
  }
}
