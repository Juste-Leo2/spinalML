// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.io

import spinal.core._
import spinal.core.formal._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.io.{PllResetSync, UartSoC}

/**
 * Formal verification of [[PllResetSync]] async-assert / 2-cycle sync-deassert reset
 * and [[UartSoC.quiesceAxiMasterWhenReset]] AXI4 isolation during reset/POR.
 */
class PllResetSyncFormal extends Component {
  val dut = FormalDut(new Component {
    val io = new Bundle {
      val rawReset  = in Bool()
      val syncReset = out Bool()
    }
    val syncArea = PllResetSync(socClock = clockDomain.clock, rawReset = io.rawReset)
    io.syncReset := syncArea.syncReset
  })

  anyseq(dut.io.rawReset)
  assumeInitial(dut.io.rawReset)

  // Async assert: whenever rawReset is active, syncReset must stay asserted immediately.
  when(dut.io.rawReset) {
    assert(dut.io.syncReset)
  }

  // 2-stage sync deassert: after rawReset drops, syncReset remains asserted across the next cycle.
  when(pastValid() && past(dut.io.rawReset)) {
    assert(dut.io.syncReset)
  }

  cover(!dut.io.rawReset && !dut.io.syncReset)
}

class UartSoCAxiQuiesceFormal extends Component {
  val axiCfg = Axi4Config(addressWidth = 16, dataWidth = 32, idWidth = 2)
  val dut = FormalDut(new Component {
    val io = new Bundle {
      val socReset = in Bool()
      val inner    = slave(Axi4(axiCfg))
      val outer    = master(Axi4(axiCfg))
    }
    UartSoC.quiesceAxiMasterWhenReset(io.inner, io.outer, io.socReset)
  })

  anyseq(dut.io.socReset)
  anyseq(dut.io.inner.aw.valid); anyseq(dut.io.inner.aw.payload)
  anyseq(dut.io.inner.w.valid);  anyseq(dut.io.inner.w.payload)
  anyseq(dut.io.inner.b.ready)
  anyseq(dut.io.inner.ar.valid); anyseq(dut.io.inner.ar.payload)
  anyseq(dut.io.inner.r.ready)
  anyseq(dut.io.outer.aw.ready)
  anyseq(dut.io.outer.w.ready)
  anyseq(dut.io.outer.b.valid);  anyseq(dut.io.outer.b.payload)
  anyseq(dut.io.outer.ar.ready)
  anyseq(dut.io.outer.r.valid);  anyseq(dut.io.outer.r.payload)

  when(dut.io.socReset) {
    assert(!dut.io.outer.aw.valid)
    assert(!dut.io.outer.w.valid)
    assert(!dut.io.outer.ar.valid)
    assert(!dut.io.outer.b.ready)
    assert(!dut.io.outer.r.ready)
    assert(!dut.io.inner.aw.ready)
    assert(!dut.io.inner.w.ready)
    assert(!dut.io.inner.ar.ready)
    assert(!dut.io.inner.b.valid)
    assert(!dut.io.inner.r.valid)
  } otherwise {
    assert(dut.io.outer.aw.valid === dut.io.inner.aw.valid)
    assert(dut.io.outer.w.valid  === dut.io.inner.w.valid)
    assert(dut.io.outer.ar.valid === dut.io.inner.ar.valid)
    assert(dut.io.outer.b.ready  === dut.io.inner.b.ready)
    assert(dut.io.outer.r.ready  === dut.io.inner.r.ready)
    assert(dut.io.inner.aw.ready === dut.io.outer.aw.ready)
    assert(dut.io.inner.w.ready  === dut.io.outer.w.ready)
    assert(dut.io.inner.ar.ready === dut.io.outer.ar.ready)
    assert(dut.io.inner.b.valid  === dut.io.outer.b.valid)
    assert(dut.io.inner.r.valid  === dut.io.outer.r.valid)
  }

  cover(dut.io.socReset && dut.io.inner.aw.valid && !dut.io.outer.aw.valid)
  cover(!dut.io.socReset && dut.io.inner.aw.valid && dut.io.outer.aw.valid)
}

object UartSoCResetFormal {
  def main(args: Array[String]): Unit = {
    val cfg = FormalConfig
      .withSymbiYosys
      .withBMC(8)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
    cfg.doVerify(new PllResetSyncFormal, "pll_reset_sync_formal")
    cfg.doVerify(new UartSoCAxiQuiesceFormal, "uart_soc_axi_quiesce_formal")
  }
}
