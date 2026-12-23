package ddr3

import spinal.core._
import spinal.core.formal._

/**
 * SymbiYosys formal verification properties (P1-P14) for Ddr3ControllerCore.
 * Elaborated only under GenerationFlags.formal: zero impact on Ddr3Gen Verilog output.
 */
private[ddr3] object Ddr3FormalProps {
  def bind(core: Ddr3ControllerCore): Unit = {
    if (!GenerationFlags.formal) return
    when(pastValidAfterReset()) {
      checkHandshakeAndInvariants(core)
      checkReadAssembly(core)
      checkCommandFlags(core)
      checkBusContention(core)
      checkModeRegisterOrder(core)
      checkWriteDatapath(core)
    }
  }

  private def checkHandshakeAndInvariants(core: Ddr3ControllerCore): Unit = {
    import core._
    // P1: accept in IDLE (idle, no refresh) or during active same-row stream
    assert(io.req.ready === acceptReq)
    // P2: response handshake mirrors data_ready
    assert(io.rsp.valid === data_ready)
    // P4: data_ready implies busy (cleared together)
    assert(!data_ready || busy)
    // P5: init_done implies both calibrations done
    assert(!io.init_done || (wlevel_done && rcalib_done))
    // P6: DQS read strobe is all lanes or nothing
    assert(io.phy.dqs_read === B"4'b0000" || io.phy.dqs_read === B"4'b1111")
    // P12: data_ready only inside READ.
    assert(!data_ready || state === Ddr3State.READ)
    // P14: open-page invariants - never auto-refresh while a row is open, and commands match openBank.
    assert(!(state === Ddr3State.REFRESH && rowOpen))
    when((state === Ddr3State.READ || state === Ddr3State.WRITE) && cycle === config.RCD / 4 + 1) {
      assert(BA(config.RCD % 4) === openBank || trainDone)
    }
    // Reachability sanity
    cover(state === Ddr3State.CONFIG)
    cover(io.req.fire)
  }

  private def checkReadAssembly(core: Ddr3ControllerCore): Unit = {
    import core._
    // P3: 128-bit assembly wiring with locked de-rotation + cross-cycle split reassembly
    def derot(j: Int): UInt = (U(j, 4 bits) - bestRot.resize(4))(2 downto 0)
    val needRotSplit = (bestRot =/= 0)
    for (j <- 0 until 8) {
      val slot = derot(j)
      val expBeat = (needRotSplit && U(j, 3 bits) < bestRot) ? dqPrevVec(slot) | dqVec(slot)
      assert(io.rsp.rdata(j * 16 + 15 downto j * 16) === expBeat.asBits)
    }
  }

  private def checkCommandFlags(core: Ddr3ControllerCore): Unit = {
    import core._
    val cmdSlot = config.RCD % 4
    val rcdCycle = config.RCD / 4
    // P7: functional READs carry BL8 (A12) WITHOUT auto-precharge (A10=0).
    when(state === Ddr3State.READ && (cycle === rcdCycle + 1 || cycle === rcdCycle + 2)) {
      assert(A(cmdSlot)(12) && !A(cmdSlot)(10))
    }
    // P8: calibration WRITEs keep auto-precharge (A10=1); functional WRITEs keep row open (A10=0).
    when(state === Ddr3State.WRITE && cycle === rcdCycle + 1) {
      assert(A(cmdSlot)(12))
      when(trainDone) { assert(A(cmdSlot)(10)) } otherwise { assert(!A(cmdSlot)(10)) }
    }
    // P11: ZQ long calibration has A10 set.
    when(state === Ddr3State.ZQCL && cycle === config.MRD * 3 / 4 + config.MOD / 4 + 2) {
      assert(A(0)(10))
    }
  }

  private def checkBusContention(core: Ddr3ControllerCore): Unit = {
    import core._
    // P9: no DQ/DQS bus contention outside write drive windows and DQS clamps (pre-READ + periodic REFRESH).
    val wc = (config.RCD + config.CWL) / 4
    val dqCalibDrive = trainDone && (cycle === wc + 1 || cycle === wc + 2)
    val dqFuncDrive = !trainDone && (st1Valid || st2Valid || st3Valid)
    when(!(state === Ddr3State.WRITE && (dqCalibDrive || dqFuncDrive))) {
      assert(dq_oen === B"4'b1111")
    }

    val preReadClamp = (state === Ddr3State.READ) && (past(state) =/= Ddr3State.READ)
    val refreshDqsClamp = (state === Ddr3State.REFRESH) && (cycle === 2 || cycle === 3)
    when(preReadClamp || refreshDqsClamp) {
      assert(dqs_oen === B"4'b0000" && dqs_out === 0)
      if (config.isSimulation) { assert(io.phy.dqs_read === 0) } else { assert(!dqs_read_lo && !dqs_read_hi) }
    }

    val dqsCalibDrive = trainDone && (cycle === wc + 1 || cycle === wc + 2 || cycle === wc + 3)
    val dqsFuncDrive = !trainDone && (st1Valid || st2Valid || st3Valid || (wrCooldown =/= 0))
    val inWriteDqs = state === Ddr3State.WRITE && (dqsCalibDrive || dqsFuncDrive)
    when(!(state === Ddr3State.WRITE_LEVELING) && !preReadClamp && !refreshDqsClamp && !inWriteDqs) {
      assert(dqs_oen === B"4'b1111")
    }
  }

  private def checkModeRegisterOrder(core: Ddr3ControllerCore): Unit = {
    import core._
    // P10: mode-register program order MR2 -> MR3 -> MR1 -> MR0.
    val schedule = Seq(
      1 -> MR2,
      (config.MRD / 4 + 1) -> MR3,
      (config.MRD / 2 + 1) -> MR1,
      (config.MRD * 3 / 4 + 1) -> MR0
    )
    for ((targetCycle, mr) <- schedule) {
      when(state === Ddr3State.CONFIG && cycle === targetCycle) {
        assert(BA(0) === mr(15 downto 13) && A(0) === mr(12 downto 0).resized)
      }
    }
  }

  private def checkWriteDatapath(core: Ddr3ControllerCore): Unit = {
    import core._
    // P13: write datapath mapping (beats + DM vs wstrb), observable next cycle (legacy calib path).
    val wc = (config.RCD + config.CWL) / 4
    when(state === Ddr3State.WRITE && trainDone && wrMode === 0) {
      when(cycle === wc + 1) {
        assert(dq_out(7) === reqReg.wdata(15 downto 0))
        assert(dq_out(6) === 0)
        assert(dm_out(7) === ~reqReg.wstrb(1 downto 0))
        assert(dm_out(6) === B"2'b11")
      }
      when(cycle === wc + 2) {
        for (slot <- 0 until 7) {
          val lo = (slot + 1) * 16
          assert(dq_out(slot) === reqReg.wdata(lo + 15 downto lo))
          val sLo = (slot + 1) * 2
          assert(dm_out(slot) === ~reqReg.wstrb(sLo + 1 downto sLo))
        }
        assert(dq_out(7) === 0)
        assert(dm_out(7) === B"2'b11")
      }
    }
  }
}
