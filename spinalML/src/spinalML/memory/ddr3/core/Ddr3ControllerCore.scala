package ddr3

import spinal.core._
import spinal.lib._

/**
 * DDR3 Controller Core logic:
 * - Initialization sequence (Reset, CKE, MRS MR0..MR3, ZQCL)
 * - Auto-calibration (Write Leveling + Read Calibration)
 * - 128-bit burst read and write
 * - Autonomous refresh timer (7.8 us periodic)
 */
class Ddr3ControllerCore(val config: Ddr3Config = Ddr3Config()) extends Component {
  val io = new Bundle {
    // User / Arbiter interface
    val req = slave Stream(Ddr3Req(config))
    val rsp = master Flow(Ddr3Rsp())

    // Status and calibration outputs
    val init_done        = out Bool()
    val write_level_done = out Bool()
    val read_calib_done  = out Bool()
    val wstep            = out Bits(8 bits)
    val rclkpos          = out Bits(2 bits)
    val rclksel          = out Bits(3 bits)
    val best_rot         = out UInt(3 bits)
    val best_score       = out UInt(4 bits)
    val dbg_state        = out Bits(4 bits)
    val dbg_cal          = out Bits(32 bits)
    val dbg_wsweep       = out Bits(160 bits)

    // Direct interface to GowinDdr3Phy
    val phy = Ddr3CorePhyIo(config)
  }

  // DDR3 Command definitions: {nRAS, nCAS, nWE}
  val CMD_SetModeReg   = B"3'b000"
  val CMD_AutoRefresh  = B"3'b001"
  val CMD_PreCharge    = B"3'b010"
  val CMD_BankActivate = B"3'b011"
  val CMD_Write        = B"3'b100"
  val CMD_Read         = B"3'b101"
  val CMD_ZQCL         = B"3'b110"
  val CMD_NOP          = B"3'b111"

  // Mode Register definitions (DDR3-800)
  val M_BL       = B"2'b01"    // BC4 or 8 on the fly
  val M_CAS      = B"4'b0100"  // 6 cycles
  val M_CWL      = B"3'b000"   // 5 cycles
  val M_WR       = B"3'b010"   // 6 cycles
  val M_DLLReset = True
  val M_RTT_NOM  = B"3'b000"   // Disabled
  val M_RTT_WR   = B"2'b01"    // 60 ohm dynamic ODT
  val M_DRIVE    = B"2'b00"    // low drive strength
  val M_AL       = B"2'b00"

  val MR0 = B"3'b000" ## False ## M_WR ## M_DLLReset ## False ## M_CAS(3 downto 1) ## False ## M_CAS(0) ## M_BL
  val MR1 = B"3'b001" ## B"3'b000" ## M_RTT_NOM(2) ## B"2'b00" ## M_RTT_NOM(1) ## M_DRIVE(1) ## M_AL ## M_RTT_NOM(0) ## M_DRIVE(0) ## False
  val MR2 = B"3'b010" ## B"7'b0000000" ## M_CWL ## B"3'b000"
  val MR2_RTT_WR = B"3'b010" ## B"2'b00" ## M_RTT_WR ## B"3'b000" ## M_CWL ## B"3'b000"
  val MR3 = B"3'b011" ## B"13'b0"

  // State registers
  val state        = RegInit(Ddr3State.RST_WAIT)
  val cycle        = Reg(UInt(9 bits)) init(0)
  val tick_counter = Reg(UInt(17 bits)) init(if (config.isSimulation) 1 else 60000)
  val tick         = RegInit(False)

  val resetn_delay = RegInit(False)
  val CKE          = RegInit(False)
  val busy         = RegInit(True)
  val data_ready   = RegInit(False)
  val init_done_latched = RegInit(False)

  // Open-page + burst-streaming state (functional traffic only; calibration stays closed-page)
  val rowOpen       = RegInit(False)
  val openBank      = Reg(Bits(config.bankWidth bits)) init(0)
  val openRow       = Reg(Bits(config.rowWidth bits)) init(0)
  val prechForReq   = RegInit(False)

  val wrStreamOpen  = RegInit(False)
  val wrHavePending = RegInit(False)
  val wrExtraCnt    = Reg(UInt(8 bits)) init(0)
  val wrCooldown    = Reg(UInt(3 bits)) init(0)
  val st1Valid      = RegInit(False)
  val st2Valid      = RegInit(False)
  val st3Valid      = RegInit(False)
  val st1Req        = Reg(Ddr3Req(config))
  val st2Req        = Reg(Ddr3Req(config))

  val rdStreamOpen  = RegInit(False)
  val rdHavePending = RegInit(False)
  val rdExtraCnt    = Reg(UInt(8 bits)) init(0)
  val rdRspLeft     = Reg(UInt(8 bits)) init(0)

  val wlevel_done  = RegInit(False)
  val wlevel_cnt   = Reg(UInt(4 bits)) init(0)
  val wlevel_tries = Reg(UInt(9 bits)) init(0)
  val wlVoteN  = Reg(UInt(3 bits)) init(0)
  val wlVoteCnt = Reg(UInt(3 bits)) init(0)
  val wlVoteCnt0 = Reg(UInt(3 bits)) init(0)
  val wlVoteCnt1 = Reg(UInt(3 bits)) init(0)
  val wlLockedR = RegInit(False)
  val wlLockedStepR = Reg(Bits(8 bits)) init(0)
  val wstep        = Reg(Bits(8 bits)) init(if (config.isSimulation) B"8'h18" else B"8'h00")

  val rcalib_done  = RegInit(False)
  val rcalib_cnt   = Reg(UInt(4 bits)) init(0)
  // SIM-only watchdog: counts calib misses so a never-locking sweep
  // cannot hang iverilog forever (wall-clock). HW path untouched.
  // (10 bits: full sweeps with per-setting re-pin run ~1000 settled
  // iterations; 6 bits wrapped at 64 and made progress unreadable).
  val rcalib_tries = Reg(UInt(10 bits)) init(0)
  val rclkpos      = Reg(Bits(2 bits)) init(if (config.isSimulation) B"2'd0" else B"2'd0")
  val rclksel      = Reg(Bits(3 bits)) init(if (config.isSimulation) B"3'd0" else B"3'd0")
  val rburst_seen  = Reg(Bits(2 bits)) init(0)
  val dqs_hold     = RegInit(False) addAttribute("syn_keep", 1) addAttribute("keep", 1)
  val dqs_hold_hi  = if (!config.isSimulation) (RegInit(False) addAttribute("syn_keep", 1) addAttribute("keep", 1)) else null
  def setDqsHold(v: Bool): Unit = {
    dqs_hold := v
    if (!config.isSimulation) { dqs_hold_hi := v }
  }

  // Data-eye training (option 2): a known pattern is written once to block 0
  // through the normal WRITE path, then the read sweep compares full 128-bit
  // data (not just RBURST strobe detect, which is blind to partial bursts).
  // NOTE: training clobbers block 0 (undefined at power-up per JEDEC; on a
  // re-reset previous contents of block 0 are lost — documented tradeoff).
  val trainPat  = B"128'hA707A606A505A404A303A202A101A000" // 8 distinct beats (both byte lanes distinct)
  // Poison pattern (bitwise complement): written once to block 1 right after
  // the training write, so the sweep's first iteration cannot score on stale
  // self-captured training data (the always-open window self-captures every
  // write via DQSIN loopback). A missed window then latches poison (score 0,
  // correctly rejected) instead of stale training (score 8, false lock).
  val poisonPat = ~trainPat
  val bistEpoch = if (!config.isSimulation) Reg(UInt(4 bits)) init(0) else null
  private def maskForEpoch(ep: Bits): Bits = {
    val ep16 = B"6'd0" ## ep(3 downto 2) ## B"6'd0" ## ep(1 downto 0)
    ep16 ## ep16 ## ep16 ## ep16 ## ep16 ## ep16 ## ep16 ## ep16
  }
  val activeTrainPat = if (!config.isSimulation) (trainPat ^ maskForEpoch(bistEpoch.asBits)) else trainPat
  val training  = RegInit(True)
  val trainDone = RegInit(False)
  val needPoison = RegInit(False)
  val rotScorer = new Ddr3RotationScorer(activeTrainPat)
  val wserRstCnt = if (!config.isSimulation) Reg(UInt(3 bits)) init(0) else null
  val wser_rst   = if (!config.isSimulation) RegInit(False) else null
  val sweepScore = rotScorer.sweepScore
  val sweepRot   = rotScorer.sweepRot
  val bestCnt = Reg(UInt(4 bits)) init(0)
  val bestPos = Reg(Bits(2 bits)) init(B"2'd0")
  val bestSel = Reg(Bits(3 bits)) init(B"3'd0")
  val bestRot = Reg(UInt(3 bits)) init(0)
  // Write-phase (DQ/DQS OSER TCLK) calibration, one-shot per boot (t21,
  // 10/2026): the DQ OSER re-takes FCLK data on DQSW270 = DLLSTEP+WSTEP
  // while DQS uses DQSW0 = WSTEP, so across DLL anchors the DQ burst slips
  // by an integer tCK (measured: S5/S23/S40 need +1 tCK advance, S25 needs
  // 0). wrAdv selects the advanced window (data 2 beats earlier, DM follows
  // the beats). Calibrated after WL/training by BIST write+read+score over
  // {0,+1} (ties and healthy cards stay on 0); the slip is
  // anchor-independent so one lock covers survey, sweep and functional.
  val wrMode        = Reg(UInt(1 bits)) init(0) // 0=norm, 1=dqAdv(-1tCK)
  val tryMode       = Reg(UInt(1 bits)) init(0)
  val best0         = Reg(UInt(4 bits)) init(0)
  val best0Pos      = Reg(Bits(2 bits)) init(B"2'd0")
  val best0Sel      = Reg(Bits(3 bits)) init(B"3'd0")
  val best0Rot      = Reg(UInt(3 bits)) init(0)
  val bestMode      = Reg(UInt(1 bits)) init(0)
  val wBase         = Reg(Bits(8 bits)) init(0)
  val wSweepActive  = if (!config.isSimulation) RegInit(False) else null
  val wInRun        = if (!config.isSimulation) RegInit(False) else null
  val wCurStart     = if (!config.isSimulation) Reg(UInt(8 bits)) init(0) else null
  val wCurLen       = if (!config.isSimulation) Reg(UInt(8 bits)) init(0) else null
  val wBestStart    = if (!config.isSimulation) Reg(UInt(8 bits)) init(0) else null
  val wBestLen      = if (!config.isSimulation) Reg(UInt(8 bits)) init(0) else null
  val bestWstep     = Reg(Bits(8 bits)) init(0)
  val bestWCnt      = Reg(UInt(4 bits)) init(0)
  val bestWPos      = Reg(Bits(2 bits)) init(B"2'd0")
  val bestWSel      = Reg(Bits(3 bits)) init(B"3'd0")
  val bestWRot      = Reg(UInt(3 bits)) init(0)
  val bestWMode     = Reg(UInt(1 bits)) init(0)
  val bistReturn    = RegInit(False)
  // Passive calibration diagnostics packed into io.dbg_cal (no FSM impact):
  val dbg_wlWstep   = if (config.enableDebug) Reg(Bits(8 bits)) init(0) else null
  val dbg_wlFlags   = if (config.enableDebug) Reg(Bits(2 bits)) init(0) else null
  val dbg_missMask  = if (config.enableDebug) Reg(Bits(8 bits)) init(0) else null
  val best0Miss     = if (config.enableDebug) Reg(Bits(8 bits)) init(0) else null

  // Autonomous Refresh timer (every 7.8 us = 592 cycles @ 75.94MHz)
  // Sim uses a shorter period so iverilog runs cover several refreshes.
  val refreshPeriod = config.refreshPeriod
  val refresh_timer = Reg(UInt(11 bits)) init(0)
  val refresh_due   = RegInit(False)

  when(state === Ddr3State.IDLE || state === Ddr3State.READ || state === Ddr3State.WRITE || state === Ddr3State.PRECHARGE) {
    when(refresh_timer === refreshPeriod) {
      refresh_due := True
      refresh_timer := 0
    } otherwise {
      refresh_timer := refresh_timer + 1
    }
  }

  // Latch transaction request
  val reqReg = Reg(Ddr3Req(config))

  // Command & Address outputs to PHY
  val nRAS = Vec(Reg(Bool()) init(True), 4)
  val nCAS = Vec(Reg(Bool()) init(True), 4)
  val nWE  = Vec(Reg(Bool()) init(True), 4)
  val A    = Vec(Reg(Bits(config.rowWidth bits)) init(0), 4)
  val BA   = Vec(Reg(Bits(config.bankWidth bits)) init(0), 4)

  val dq_out  = Vec(Reg(Bits(16 bits)) init(0), 8)
  val dq_oen  = Reg(Bits(4 bits)) init(B"4'b1111")
  val dqs_out = Reg(Bits(8 bits)) init(0)
  val dqs_oen = Reg(Bits(4 bits)) init(B"4'b1111")
  val dm_out  = Vec(Reg(Bits(2 bits)) init(B"2'b11"), 8)

  // Helper function to set command on a specific sub-cycle
  def setCmd(subcycle: Int, cmd: Bits, baVal: Bits, aVal: Bits): Unit = {
    nRAS(subcycle) := cmd(2)
    nCAS(subcycle) := cmd(1)
    nWE(subcycle)  := cmd(0)
    BA(subcycle)   := baVal.resized
    A(subcycle)    := aVal.resized
  }

  // Anchor machinery shared by the scan and sweep handoffs (uniform with
  // the side-switch/apply paths): overwrite the s-pipeline with the target,
  // restart pos, anchor (reload rstep from the live DLL) + navigate there,
  // loop back into the anchor slots. Positioning first, no BIST write: the
  // ENUM/survey loop-backs write before each scored measurement.
  // BIST rewrite detour: refresh block 0 through WRITE (auto-precharge closes row)
  // and return to READ_CALIB is(0) preserving pass state via bistReturn.
  def bistRewrite(advanceEpoch: Boolean = false): Unit = {
    val wrPat = if (!config.isSimulation && advanceEpoch) {
      val nextEp = bistEpoch + 1
      bistEpoch := nextEp
      trainPat ^ maskForEpoch(nextEp.asBits)
    } else {
      activeTrainPat
    }
    reqReg.write := True
    reqReg.addr := 0
    reqReg.wdata := wrPat
    reqReg.wstrb := B"16'hFFFF"
    trainDone := True
    needPoison := False
    bistReturn := True
    state := Ddr3State.WRITE
    cycle := 0
  }

  /** Drives DDR3_DQS low (`0`) for one cycle to prevent Hi-Z differential drift. */
  def clampDqsLow(): Unit = {
    dqs_oen := B"4'b0000"
    dqs_out := 0
  }

  /**
   * Transitions into READ while pinning WPOINT/RPOINT (HOLD=1) and clamping
   * DDR3_DQS low for 1 pclk while dqs_en is still closed: prevents Hi-Z DQS
   * drift after long idle periods from firing a spurious WPOINT edge before
   * the DRAM READ preamble arrives.
   */
  def enterRead(startCycle: UInt): Unit = {
    setDqsHold(True)
    clampDqsLow()
    rdStreamOpen  := True
    rdHavePending := False
    rdExtraCnt    := 0
    rdRspLeft     := 1
    state         := Ddr3State.READ
    cycle         := startCycle
  }

  // Monitor rburst strobe
  when(io.phy.rburst(0)) { rburst_seen(0) := True }
  when(io.phy.rburst(1)) { rburst_seen(1) := True }

  // Generate dqs_read pulse, 4 pclk wide: the rd pipeline (divide-by-4
  // serializers) turns N pclk of dqs_read into ~N*10 ns of rd_en. A
  // double-burst read spans burst1-start to burst2-end (~30 ns), so the
  // window must stay open across BOTH bursts for WPOINT to accumulate all
  // 8 FIFO slots. A 2-cycle pulse covered burst 1 only (VCD-proven:
  // rd_en drained at burst-1 end, dqs_en closed on its trailing edge,
  // burst 2 arrived with the window shut). Same start, longer tail.
  //
  // The pulse is ALSO asserted during WRITE: this keeps dqs_en permanently
  // open after init, which kills the history-dependent pre-arm edge.
  // dqs_en rising while DQSIN is Hi-Z makes DQSR90 go 0->X (a Verilog
  // posedge) that pre-loads wpt_q, so the preamble latches a bonus WPOINT
  // step (rotation 4); with dqs_en already open the preamble is consumed
  // silently (rotation 2). Whether dqs_en had decayed since the previous
  // access decided the rotation - VCD proven: reads 1-2 rot 4, reads 3+
  // rot 2. With the window held open across writes, dqs_en only ever rises
  // while DQSIN is driven (write strobe / read bursts), never 0->X, so
  // every capture runs un-pre-armed (rot 2), from calib to functional reads.
  // Side effect (harmless): the write strobe self-captures write data into
  // the FIFO via DQSIN loopback; the next read's HOLD reset + full double
  // burst overwrite every slot.
  val rdCyc = rclkpos.asUInt.resize(9) + config.RCD / 4
  val rotSplit = (bestRot =/= 0).asUInt.resize(9)
  val dqs_read    = if (config.isSimulation) Reg(Bits(4 bits)) init(0) else null
  val dqs_read_lo = if (!config.isSimulation) (RegInit(False) addAttribute("syn_keep", 1) addAttribute("keep", 1)) else null
  val dqs_read_hi = if (!config.isSimulation) (RegInit(False) addAttribute("syn_keep", 1) addAttribute("keep", 1)) else null
  if (config.isSimulation) {
    dqs_read := 0
    when(state === Ddr3State.READ_CALIB &&
         (cycle === rdCyc || cycle === rdCyc + 1 || cycle === rdCyc + 2 || cycle === rdCyc + 3)) {
      dqs_read := B"4'b1111"
    }
    when(state === Ddr3State.READ &&
         (cycle >= rdCyc && cycle <= (rdCyc + 3 + rotSplit + rdExtraCnt.resize(9)))) {
      dqs_read := B"4'b1111"
    }
    when(state === Ddr3State.WRITE) {
      dqs_read := B"4'b1111"
    }
  } else {
    dqs_read_lo := False
    dqs_read_hi := False
    when(state === Ddr3State.READ_CALIB &&
         (cycle >= rdCyc && cycle <= rdCyc + 7 && cycle <= 10)) {
      dqs_read_lo := True
      dqs_read_hi := True
    }
    when(state === Ddr3State.READ &&
         (cycle >= rdCyc && cycle <= (rdCyc + 7 + rotSplit + rdExtraCnt.resize(9)) && cycle <= (U(10, 9 bits) + rotSplit + rdExtraCnt.resize(9)))) {
      dqs_read_lo := True
      dqs_read_hi := True
    }
  }

  // Open-page row decode on incoming request (never depends on io.req.valid)
  val inBlk     = io.req.addr
  val inRow     = inBlk(config.colWidth - 4 + config.rowWidth downto config.colWidth - 3).asBits
  val inBank    = inBlk(config.colWidth - 4 + config.rowWidth + config.bankWidth downto config.colWidth - 3 + config.rowWidth).asBits
  val inSameRow = (inBank === openBank) && (inRow === openRow)

  val canAcceptWrStream = (state === Ddr3State.WRITE) && !trainDone && wrStreamOpen && !refresh_due &&
                          (wrExtraCnt < 127) && (cycle >= config.RCD / 4) && io.req.write && inSameRow
  val canAcceptRdStream = (state === Ddr3State.READ) && rdStreamOpen && !refresh_due &&
                          (rdExtraCnt < 127) && (cycle >= config.RCD / 4 + 1) && !io.req.write && inSameRow

  // Ready to accept user requests in IDLE (no refresh due) or during same-row streaming
  val acceptReq = ((state === Ddr3State.IDLE) && !busy && !refresh_due) || canAcceptWrStream || canAcceptRdStream
  io.req.ready := acceptReq

  // Main FSM
  when(io.phy.rst_lock_n) {
    // Defaults every cycle
    for (i <- 0 until 4) {
      nRAS(i) := True
      nCAS(i) := True
      nWE(i)  := True
      A(i)    := 0
      BA(i)   := 0
    }
    for (j <- 0 until 8) { dm_out(j) := B"2'b11" }
    dqs_oen := B"4'b1111"
    dq_oen  := B"4'b1111"
    dqs_out := 0
    setDqsHold(False)
    if (!config.isSimulation) { wser_rst := False }

    val fsmPaused = if (!config.isSimulation) (wserRstCnt =/= 0) else False
    if (!config.isSimulation) {
      when(wserRstCnt =/= 0) {
        wserRstCnt := wserRstCnt - 1
        wser_rst := (wserRstCnt > 2)
      }
    }
    when(!fsmPaused) {
    cycle := (cycle === 511) ? U(511, 9 bits) | (cycle + 1)
    tick := (tick_counter === 1)
    tick_counter := (tick_counter === 0) ? U(0, 17 bits) | (tick_counter - 1)

    switch(state) {
      is(Ddr3State.RST_WAIT) {
        when(tick) {
          resetn_delay := True
          tick_counter := (if (config.isSimulation) U(19, 17 bits) else U(500 * config.usec + 20, 17 bits))
          state := Ddr3State.CKE_WAIT
        }
      }

      is(Ddr3State.CKE_WAIT) {
        when(tick_counter === 15) {
          CKE := True
        }
        when(tick) {
          state := Ddr3State.CONFIG
          cycle := 0
        }
      }

      is(Ddr3State.CONFIG) {
        switch(cycle) {
          is(0) {
            setCmd(0, CMD_SetModeReg, MR2(15 downto 13), MR2(12 downto 0))
          }
          is(config.MRD / 4) { // cycle 2
            setCmd(0, CMD_SetModeReg, MR3(15 downto 13), MR3(12 downto 0))
          }
          is(config.MRD / 2) { // cycle 4
            setCmd(0, CMD_SetModeReg, MR1(15 downto 13), MR1(12 downto 0))
          }
          is(config.MRD * 3 / 4) { // cycle 6
            setCmd(0, CMD_SetModeReg, MR0(15 downto 13), MR0(12 downto 0))
          }
          is(config.MRD * 3 / 4 + config.MOD / 4 + 1) { // cycle 10
            // ZQCL (long calibration): BA=0, A[10]=1. CAUTION: bit 10, not bit 0!
            setCmd(0, CMD_ZQCL, B"3'b0", (B"1'b1".resize(config.rowWidth) |<< 10))
            // Wait tZQinit (512 CK for sg25). Sim uses a realistic wait so the
            // Micron model completes init (else every read errors + $stop spam).
            tick_counter := (if (config.isSimulation) U(130, 17 bits) else U(514, 17 bits))
            state := Ddr3State.ZQCL
          }
        }
      }

      is(Ddr3State.ZQCL) {
        when(tick) {
          state := Ddr3State.WRITE_LEVELING
          cycle := 0
        }
      }

      is(Ddr3State.WRITE_LEVELING) {
        switch(cycle) {
          is(0) {
            // Enter write leveling mode: MR1[7] = 1, RTT_NOM = 60 ohm
            val mr1_wlevel = MR1 | B"16'h0084"
            setCmd(0, CMD_SetModeReg, mr1_wlevel(15 downto 13), mr1_wlevel(12 downto 0))
            wlevel_cnt := 0
            wlVoteN := 0
            wlVoteCnt := 0
          }
          is(config.WLMRD / 4 - 1, config.WLMRD / 4 + 1, config.WLMRD / 4 + 2,
             config.WLMRD / 4 + 3, config.WLMRD / 4 + 4, config.WLMRD / 4 + 5) {
            dqs_out := 0
            dqs_oen := 0
          }
          is(config.WLMRD / 4) {
            dqs_out := B"8'b0101_0101" // Test strobe pulse (D0=1, D1=0, D2=1, D3=0...)
            dqs_oen := 0
          }
          is(config.WLMRD / 4 + 6) {
            dqs_out := 0
            dqs_oen := 0
            // WL echo sample shared by the lock logic and the passive
            // instrumentation below (same node, no timing change).
            val wlMatch = io.phy.dq_raw(0) && io.phy.dq_raw(8)
            // Majority vote over WL_VOTES strobes per wstep: on silicon a
            // ~1ns echo sampled by a 10ns clock is jitter-dominated, so a
            // single sample flickers (HW showed sporadic n=02 locks at
            // varying W). Verdict needs WL_VOTE_TH hits out of WL_VOTES.
            // In sim (deterministic) verdicts equal raw samples.
            val wlVerdict = (wlVoteCnt + wlMatch.asUInt) >= config.WL_VOTE_TH
            when(wlVoteN === (config.WL_VOTES - 1)) {
              wlVoteN := 0
              wlVoteCnt := 0
              wlevel_tries := wlevel_tries + 1
              if (config.enableDebug) {
                when(wlevel_tries === 0 && wlVerdict) { dbg_wlFlags(0) := True }
                when(wstep === 7 && wlVerdict)        { dbg_wlFlags(1) := True }
              }
            // Watchdog: after 2 full wstep turns with no lock, stop looping
            // and continue with a sentinel (W=FF on UART). A silent infinite
            // loop here bricks the board with zero diagnostics; the data-eye
            // sweep downstream scores low instead (visible C), and the UART
            // progress line shows where we are.
            when(wlevel_tries === 511) {
              wlevel_done := True
              wstep := B"8'hFF"
              if (config.enableDebug) dbg_wlWstep := B"8'hFF"
              setCmd(0, CMD_SetModeReg, MR1(15 downto 13), MR1(12 downto 0)) // exit write leveling
            } elsewhen(!wlVerdict || wstep.asUInt < 8) {
              // Warmup: never lock below wstep 8. The first strobes after
              // entering WL mode can sample stale DQ (HW locked W=00 with
              // n=02 on what looks like a startup remnant, not a window).
              // Keep advancing wstep and resetting wlevel_cnt across 0-7 so
              // an early edge (< 8) does not stall until the 511 watchdog.
              wstep := (wstep.asUInt + 1).asBits
              wlevel_cnt := 0
              cycle := config.WLMRD / 4 - 1 // loop back
            } otherwise {
              wlevel_cnt := wlevel_cnt + 1
              when(wlevel_cnt === config.wlevelCount - 1) {
                wlevel_done := True
                if (config.enableDebug) dbg_wlWstep := wstep
                // Apply the lock offset (default 0 = lock where counted).
                wstep := (wstep.asUInt.resize(9).asSInt + S(config.WL_LOCK_OFF, 9 bits))(7 downto 0).asBits
                setCmd(0, CMD_SetModeReg, MR1(15 downto 13), MR1(12 downto 0)) // exit write leveling
              } otherwise {
                cycle := config.WLMRD / 4 - 1
              }
            }
          } otherwise {
              // Vote still open: accumulate this strobe, restrobe same wstep.
              when(wlMatch) {
                wlVoteCnt := wlVoteCnt + 1
              }
              wlVoteN := wlVoteN + 1
              cycle := config.WLMRD / 4 - 1 // loop back, no step
            }
          }
          is((config.WLMRD + config.MRD) / 4 + 6) {
            // Turn on dynamic ODT (MR2_RTT_WR)
            setCmd(0, CMD_SetModeReg, MR2_RTT_WR(15 downto 13), MR2_RTT_WR(12 downto 0))
          }
          is((config.WLMRD + config.MRD + config.MOD) / 4 + 6) {
            if (!config.isSimulation) {
              wserRstCnt := 5
              wBase := wstep
              wstep := Mux(wstep.asUInt >= 64, wstep.asUInt - 64, U(0, 8 bits)).asBits
              wSweepActive := True
              wInRun := False
              wCurStart := 0
              wCurLen := 0
              wBestStart := 0
              wBestLen := 0
            }
            bestWCnt := 0
            bestWstep := wstep
            // Enter IDLE with training=True so training+poison writes execute
            // immediately before the single-pass READ_CALIB eye survey.
            busy  := False
            state := Ddr3State.IDLE
            cycle := 0
          }
        }
      }

      is(Ddr3State.READ_CALIB) {
        switch(cycle) {
          is(0) {
            setCmd(0, CMD_BankActivate, B"3'b0", B"0".resized)
            setDqsHold(True)
            when(bistReturn) {
              bistReturn := False
            } otherwise {
              tryMode := 0
              wrMode := 0
              bestMode := 0
              if (config.enableDebug) {
                dbg_missMask := 0
                best0Miss := 0
              }
              rcalib_cnt := 0
              rcalib_tries := 0
              bestCnt := 0
              bestPos := rclkpos
              bestSel := rclksel
              bestRot := 0
            }
          }
          is(config.RCD / 4) {
            setCmd(2, CMD_Read, B"3'b0", B"1'b1".resize(config.rowWidth) |<< 12)
            rburst_seen := 0
          }
          is(config.RCD / 4 + 1) {
            setCmd(2, CMD_Read, B"3'b0", B"1'b1".resize(config.rowWidth) |<< 12)
          }
          val latchCyc = if (config.isSimulation) (config.RCD / 4 + 10) else (config.RCD / 4 + 9)
          val evalBase = latchCyc + 1
          when(cycle >= evalBase && cycle < evalBase + 8) {
            rotScorer.evalStep((cycle - evalBase).resize(3))
          }
          is(latchCyc) {
            rotScorer.trainLatch := (io.phy.dq_in(7) ## io.phy.dq_in(6) ## io.phy.dq_in(5) ## io.phy.dq_in(4) ##
                                     io.phy.dq_in(3) ## io.phy.dq_in(2) ## io.phy.dq_in(1) ## io.phy.dq_in(0))
          }
          is(evalBase + 8) {
            if (!GenerationFlags.formal) {
              report(L"RCALIB chk pos=$rclkpos sel=$rclksel seen=$rburst_seen score=$sweepScore rot=$sweepRot latch=${rotScorer.trainLatch} best=$bestCnt tries=$rcalib_tries")
            }
            rcalib_cnt := 0
            rcalib_tries := rcalib_tries + 1

            when(sweepScore > bestCnt) {
              bestCnt := sweepScore
              bestPos := rclkpos
              bestSel := rclksel
              bestRot := sweepRot
              if (config.enableDebug) dbg_missMask := rotScorer.sweepMiss
            }
            rclksel := (rclksel.asUInt + 1).asBits
            when(rclksel === 7) {
              rclkpos := (rclkpos.asUInt + 1).asBits
            }

            when(rcalib_tries === 40) {
              rclkpos := bestPos
              rclksel := bestSel
              val sweepActive = if (!config.isSimulation) wSweepActive else False
              when(bestCnt === 8 && (tryMode === 0 || !Bool(config.isSimulation)) && !sweepActive) {
                if (!GenerationFlags.formal) {
                  report(L"RCALIB lock best pos=$bestPos sel=$bestSel rot=$bestRot score=$bestCnt")
                }
                rcalib_done := True
                setCmd(0, CMD_PreCharge, B"3'b0", B"0".resized)
              } otherwise {
                when(tryMode === 0 || bestCnt > best0) {
                  best0 := bestCnt
                  bestMode := wrMode
                  best0Pos := bestPos
                  best0Sel := bestSel
                  best0Rot := bestRot
                  if (config.enableDebug) best0Miss := dbg_missMask
                }
                when(tryMode === 0 && !(sweepActive && bestCnt === 8)) {
                  tryMode := 1
                  wrMode := 1
                  rcalib_tries := 0
                  bestCnt := 0
                  bistRewrite(advanceEpoch = true)
                } otherwise {
                  val effCnt  = (bestCnt <= best0) ? best0    | bestCnt
                  val effPos  = (bestCnt <= best0) ? best0Pos | bestPos
                  val effSel  = (bestCnt <= best0) ? best0Sel | bestSel
                  val effRot  = (bestCnt <= best0) ? best0Rot | bestRot
                  val effMode = (bestCnt <= best0) ? bestMode | wrMode
                  when(bestCnt <= best0) {
                    bestCnt := best0
                    bestPos := best0Pos
                    bestSel := best0Sel
                    bestRot := best0Rot
                    rclkpos := best0Pos
                    rclksel := best0Sel
                    wrMode := bestMode
                    if (config.enableDebug) dbg_missMask := best0Miss
                  }
                  if (!config.isSimulation) {
                    when(wSweepActive) {
                      when(effCnt > bestWCnt) {
                        bestWCnt  := effCnt
                        bestWstep := wstep
                        bestWPos  := effPos
                        bestWSel  := effSel
                        bestWRot  := effRot
                        bestWMode := effMode
                      }
                      val isEight      = effCnt === 8
                      val nextLen      = Mux(wInRun, wCurLen + 1, U(1, 8 bits))
                      val nextStart    = Mux(wInRun, wCurStart, wstep.asUInt)
                      val newBest      = isEight && (nextLen > wBestLen)
                      val finBestLen   = Mux(newBest, nextLen, wBestLen)
                      val finBestStart = Mux(newBest, nextStart, wBestStart)
                      when(isEight) {
                        wInRun    := True
                        wCurStart := nextStart
                        wCurLen   := nextLen
                        when(newBest) {
                          wBestLen   := nextLen
                          wBestStart := nextStart
                        }
                      } otherwise {
                        wInRun  := False
                        wCurLen := 0
                      }
                      val sumMax = wBase.asUInt.resize(9) + 64
                      val wMax   = Mux(sumMax > 255, U(255, 8 bits), sumMax.resize(8))
                      when(wstep.asUInt.resize(9) + 2 <= wMax.resize(9)) {
                        wstep := (wstep.asUInt + 2).asBits
                      } otherwise {
                        wSweepActive := False
                        when(finBestLen > 0) {
                          wstep := (finBestStart + (finBestLen - 1)).asBits
                        } elsewhen(effCnt > bestWCnt) {
                          wstep := wstep
                        } otherwise {
                          wstep := bestWstep
                        }
                      }
                      wserRstCnt := 5
                      tryMode := 0
                      wrMode := 0
                      bestMode := 0
                      best0 := 0
                      rcalib_tries := 0
                      bestCnt := 0
                      rclkpos := 0
                      rclksel := 0
                      bestRot := 0
                      bistRewrite(advanceEpoch = true)
                    } otherwise {
                      when(effCnt < bestWCnt && wBestLen === 0) {
                        bestCnt := bestWCnt
                        wstep   := bestWstep
                        bestPos := bestWPos
                        bestSel := bestWSel
                        bestRot := bestWRot
                        rclkpos := bestWPos
                        rclksel := bestWSel
                        wrMode  := bestWMode
                      }
                      if (!GenerationFlags.formal) {
                        report(L"RCALIB lock best pos=$bestPos sel=$bestSel rot=$bestRot score=$bestCnt")
                      }
                      rcalib_done := True
                      setCmd(0, CMD_PreCharge, B"3'b0", B"0".resized)
                    }
                  } else {
                    if (!GenerationFlags.formal) {
                      report(L"RCALIB lock best pos=$bestPos sel=$bestSel rot=$bestRot score=$bestCnt")
                    }
                    rcalib_done := True
                    setCmd(0, CMD_PreCharge, B"3'b0", B"0".resized)
                  }
                }
              }
            } otherwise {
              bistRewrite()
            }
          }
          is((if (config.isSimulation) (config.RCD / 4 + 10) else (config.RCD / 4 + 9)) + 9 + config.RP / 4) {
            busy  := False
            state := Ddr3State.IDLE
          }
        }
      }

      is(Ddr3State.IDLE) {
        when(training) {
          // Training write: preload block-0 pattern req, reuse the WRITE
          // path (with auto-precharge: row closed after, re-ACTed by calib).
          training := False
          trainDone := True
          needPoison := True
          reqReg.write := True
          reqReg.addr := 0
          reqReg.wdata := trainPat
          reqReg.wstrb := B"16'hFFFF"
          setCmd(0, CMD_BankActivate, B"3'b0", B"0".resized)
          state := Ddr3State.WRITE
          cycle := 1
          busy := True
        } elsewhen(needPoison) {
          // Poison write: block-1 complement pattern, same WRITE path.
          // Self-captures poison into the FIFO (window open) and raises
          // dqs_en cleanly (defined strobe, no 0->X pre-arm), so sweep-2
          // iteration 0 latches poison on a missed window (score 0) instead
          // of stale training (false 8). After: straight to the sweep.
          needPoison := False
          trainDone := True
          reqReg.write := True
          reqReg.addr := 1
          reqReg.wdata := poisonPat
          reqReg.wstrb := B"16'hFFFF"
          setCmd(0, CMD_BankActivate, B"3'b0", B"0".resized)
          state := Ddr3State.WRITE
          cycle := 1
          busy := True
        } elsewhen(refresh_due) {
          // Autonomous refresh (close open row first if needed)
          when(rowOpen) {
            setCmd(0, CMD_PreCharge, B"3'b0", B"16'h0400".resized) // A[10]=1: precharge all banks
            rowOpen     := False
            prechForReq := False
            state       := Ddr3State.PRECHARGE
            cycle       := 1
            busy        := True
          } otherwise {
            setCmd(0, CMD_AutoRefresh, B"3'b0", B"0".resized)
            state := Ddr3State.REFRESH
            cycle := 1
            busy  := True
            refresh_due := False
          }
        } elsewhen(io.req.valid) {
          reqReg := io.req.payload
          val blockIdx = io.req.addr
          val row  = blockIdx(config.colWidth - 4 + config.rowWidth downto config.colWidth - 3).asBits
          val bank = blockIdx(config.colWidth - 4 + config.rowWidth + config.bankWidth downto config.colWidth - 3 + config.rowWidth).asBits
          val isRowHit = rowOpen && (bank === openBank) && (row === openRow)

          when(rowOpen && !isRowHit) {
            // Row miss: precharge current row, then ACTIVATE & run request
            setCmd(0, CMD_PreCharge, B"3'b0", B"16'h0400".resized)
            rowOpen     := False
            prechForReq := True
            state       := Ddr3State.PRECHARGE
            cycle       := 1
            busy        := True
          } otherwise {
            when(!rowOpen) {
              setCmd(0, CMD_BankActivate, bank, row.resized)
              rowOpen  := True
              openBank := bank
              openRow  := row
            }
            busy := True
            when(io.req.write) {
              wrStreamOpen  := True
              wrHavePending := False
              wrExtraCnt    := 0
              wrCooldown    := 0
              st1Valid      := False
              st2Valid      := False
              st3Valid      := False
              state         := Ddr3State.WRITE
              cycle         := (isRowHit ? U(config.RCD / 4, 9 bits) | U(1, 9 bits))
            } otherwise {
              enterRead(isRowHit ? U(config.RCD / 4, 9 bits) | U(1, 9 bits))
            }
          }
        }
      }

      is(Ddr3State.PRECHARGE) {
        // Wait tRP (6 tCK -> 2 pclk = 8 tCK between PRE and next ACT/REF)
        when(cycle === (config.RP + 3) / 4) {
          when(prechForReq) {
            prechForReq := False
            val blockIdx = reqReg.addr
            val row  = blockIdx(config.colWidth - 4 + config.rowWidth downto config.colWidth - 3).asBits
            val bank = blockIdx(config.colWidth - 4 + config.rowWidth + config.bankWidth downto config.colWidth - 3 + config.rowWidth).asBits
            setCmd(0, CMD_BankActivate, bank, row.resized)
            rowOpen  := True
            openBank := bank
            openRow  := row
            when(reqReg.write) {
              wrStreamOpen  := True
              wrHavePending := False
              wrExtraCnt    := 0
              wrCooldown    := 0
              st1Valid      := False
              st2Valid      := False
              st3Valid      := False
              state         := Ddr3State.WRITE
              cycle         := 1
            } otherwise {
              enterRead(U(1, 9 bits))
            }
          } otherwise {
            setCmd(0, CMD_AutoRefresh, B"3'b0", B"0".resized)
            refresh_due := False
            state       := Ddr3State.REFRESH
            cycle       := 1
          }
        }
      }

      is(Ddr3State.READ) {
        // Double-burst-warmed streaming functional read (open-page, A[10]=0):
        // burst 1 warms up dqs_en/WPOINT, burst 2..2+rdExtraCnt stream 16B/pclk.
        val blockIdx = reqReg.addr
        val col  = (blockIdx(config.colWidth - 4 downto 0) @@ U"3'b000").asBits
        val bank = blockIdx(config.colWidth - 4 + config.rowWidth + config.bankWidth downto config.colWidth - 3 + config.rowWidth).asBits
        val readA = (col.resized | B"16'h1000".resized) // A[12]=1 (BL8), A[10]=0 (keep row open)

        when(cycle === config.RCD / 4) {
          setCmd(config.RCD % 4, CMD_Read, bank, readA)
        }

        when(cycle === config.RCD / 4 + 1 || rdHavePending) {
          setCmd(config.RCD % 4, CMD_Read, bank, readA)
        }

        val rdIncr = canAcceptRdStream && io.req.valid
        when(cycle >= config.RCD / 4 + 1) {
          when(rdIncr) {
            reqReg        := io.req.payload
            rdHavePending := True
            rdExtraCnt    := rdExtraCnt + 1
          } otherwise {
            rdHavePending := False
            rdStreamOpen  := False
          }
        } otherwise {
          rdHavePending := False
        }

        val baseReadyCyc = if (config.isSimulation) (config.RCD / 4 + 9) else (config.RCD / 4 + 8)
        val readyCyc     = baseReadyCyc + rotSplit
        val rdDecr = (cycle >= readyCyc) && (rdRspLeft =/= 0)
        data_ready := rdDecr
        rdRspLeft  := rdRspLeft + rdIncr.asUInt.resize(8) - rdDecr.asUInt.resize(8)

        when(!rdStreamOpen && !rdHavePending && (rdRspLeft === 0) && !data_ready && (cycle >= readyCyc + 2)) {
          busy  := False
          state := Ddr3State.IDLE
        }
      }

      is(Ddr3State.WRITE) {
        val blockIdx = reqReg.addr
        val col  = (blockIdx(config.colWidth - 4 downto 0) @@ U"3'b000").asBits
        val bank = blockIdx(config.colWidth - 4 + config.rowWidth + config.bankWidth downto config.colWidth - 3 + config.rowWidth).asBits

        def driveDm(r: Ddr3Req, halfWord: Int): Bits = ~r.wstrb(halfWord * 2 + 1 downto halfWord * 2)

        val isFirstWr  = (cycle === config.RCD / 4)
        val issueWrCmd = trainDone ? isFirstWr | (isFirstWr || wrHavePending)
        val wrAccept   = !trainDone && canAcceptWrStream && io.req.valid

        when(issueWrCmd) {
          val writeA = trainDone ? (col.resized | B"16'h1400".resized) | (col.resized | B"16'h1000".resized)
          setCmd(config.RCD % 4, CMD_Write, bank, writeA)
        }

        st1Valid := issueWrCmd
        when(issueWrCmd) { st1Req := reqReg }
        st2Valid := st1Valid
        st2Req   := st1Req
        st3Valid := st2Valid

        when(trainDone) {
          when(cycle === U(28 / 4, 9 bits)) {
            trainDone := False
            when(needPoison) {
              state := Ddr3State.IDLE
              cycle := 0
            } otherwise {
              state := Ddr3State.READ_CALIB
              cycle := 0
            }
          }
        } otherwise {
          when(wrAccept) {
            reqReg        := io.req.payload
            wrHavePending := True
            wrExtraCnt    := wrExtraCnt + 1
          } otherwise {
            wrHavePending := False
            wrStreamOpen  := False
          }

          when(issueWrCmd) {
            wrCooldown := U(4, 3 bits)
          } elsewhen(wrCooldown =/= 0) {
            wrCooldown := wrCooldown - 1
          }

          when(!issueWrCmd && !st1Valid && !st2Valid && !st3Valid && (wrCooldown === 0)) {
            busy  := False
            state := Ddr3State.IDLE
          }
        }

        when(st1Valid && !st2Valid) {
          dqs_out := B"8'b0100_0000"
          dqs_oen := B"4'b0011"
          when(wrMode === 0) {
            dq_oen    := B"4'b0111"
            dq_out(6) := 0
            dq_out(7) := st1Req.wdata(15 downto 0)
            dm_out(6) := B"2'b11"
            dm_out(7) := driveDm(st1Req, 0)
          } otherwise {
            dq_oen    := B"4'b0011"
            dq_out(4) := 0
            dm_out(4) := B"2'b11"
            for (j <- 0 until 3) {
              dq_out(5 + j) := st1Req.wdata(j * 16 + 15 downto j * 16)
              dm_out(5 + j) := driveDm(st1Req, j)
            }
          }
        } elsewhen(st2Valid) {
          dqs_out := B"8'b0101_0101"
          dqs_oen := B"4'b0000"
          dq_oen  := B"4'b0000"
          when(wrMode === 0) {
            for (j <- 0 until 7) {
              dq_out(j) := st2Req.wdata((j + 1) * 16 + 15 downto (j + 1) * 16)
              dm_out(j) := driveDm(st2Req, j + 1)
            }
            when(st1Valid) {
              dq_out(7) := st1Req.wdata(15 downto 0)
              dm_out(7) := driveDm(st1Req, 0)
            } otherwise {
              dq_out(7) := 0
              dm_out(7) := B"2'b11"
            }
          } otherwise {
            for (j <- 0 until 5) {
              dq_out(j) := st2Req.wdata((j + 3) * 16 + 15 downto (j + 3) * 16)
              dm_out(j) := driveDm(st2Req, j + 3)
            }
            when(st1Valid) {
              for (j <- 0 until 3) {
                dq_out(5 + j) := st1Req.wdata(j * 16 + 15 downto j * 16)
                dm_out(5 + j) := driveDm(st1Req, j)
              }
            } otherwise {
              for (j <- 5 until 8) {
                dq_out(j) := 0
                dm_out(j) := B"2'b11"
              }
            }
          }
        } elsewhen(st3Valid) {
          dqs_out := 0
          dqs_oen := B"4'b1110"
          dq_oen  := B"4'b1111"
        }
      }

      is(Ddr3State.REFRESH) {
        // Re-clamp DQS low every 7.8 us refresh (tRFC dead time, zero DRAM traffic)
        // so differential DQS lines never float in Hi-Z across long idle periods.
        when(cycle === 1 || cycle === 2) {
          clampDqsLow()
        }
        // Wait full tRFC (not just tRC): the next ACT too early corrupts DRAM contents.
        when(cycle === config.RFC / 4) {
          busy  := False
          state := Ddr3State.IDLE
        }
      }
    }
    }
  } otherwise {
    // Reset condition: park ALL bus-driving regs (OEN high = Hi-Z) so no
    // stale drive persists across a reset. Same values as the per-cycle
    // defaults: zero functional change, but provably clean.
    busy := True
    data_ready := False
    CKE := False
    for (i <- 0 until 4) {
      nRAS(i) := True
      nCAS(i) := True
      nWE(i)  := True
    }
    dq_oen := B"4'b1111"
    dqs_oen := B"4'b1111"
    dqs_out := 0
    for (i <- 0 until 8) { dm_out(i) := B"2'b11" }
    for (i <- 0 until 8) {
      dq_out(i) := 0
    }
    if (config.isSimulation) {
      dqs_read := 0
    } else {
      dqs_read_lo := False
      dqs_read_hi := False
    }
    setDqsHold(False)
    tick_counter := (if (config.isSimulation) U(1, 17 bits) else U(60000, 17 bits))
    tick := False
    cycle := 0
    wlevel_cnt := 0
    wlevel_tries := 0
    wlVoteN := 0
    wlVoteCnt := 0
    wlVoteCnt0 := 0
    wlVoteCnt1 := 0
    wlLockedR := False
    wlLockedStepR := 0
    wlevel_done := False
    wstep := (if (config.isSimulation) B"8'h18" else B"8'h00")
    rcalib_cnt := 0
    rcalib_done := False
    rcalib_tries := 0
    bistReturn := False
    bestRot := 0
    wrMode := 0
    tryMode := 0
    best0 := 0
    best0Pos := B"2'd0"
    best0Sel := B"3'd0"
    best0Rot := 0
    bestMode := 0
    wBase := 0
    if (!config.isSimulation) {
      wSweepActive := False
      wInRun := False
      wCurStart := 0
      wCurLen := 0
      wBestStart := 0
      wBestLen := 0
    }
    bestWstep := 0
    bestWCnt := 0
    bestWPos := B"2'd0"
    bestWSel := B"3'd0"
    bestWRot := 0
    bestWMode := 0
    if (config.enableDebug) {
      dbg_wlWstep := 0
      dbg_wlFlags := 0
      dbg_missMask := 0
      best0Miss := 0
    }
    rotScorer.resetScorer()
    if (!config.isSimulation) { bistEpoch := 0 }
    training := True
    trainDone := False
    needPoison := False
    rclkpos := (if (config.isSimulation) B"2'd0" else B"2'd0")
    rclksel := (if (config.isSimulation) B"3'd0" else B"3'd0")
    init_done_latched := False
    rowOpen := False
    openBank := 0
    openRow := 0
    prechForReq := False
    wrStreamOpen := False
    wrHavePending := False
    wrExtraCnt := 0
    wrCooldown := 0
    st1Valid := False
    st2Valid := False
    st3Valid := False
    rdStreamOpen := False
    rdHavePending := False
    rdExtraCnt := 0
    rdRspLeft := 0
    rburst_seen := 0
    resetn_delay := False
    if (!config.isSimulation) {
      wserRstCnt := 0
      wser_rst := False
    }
    state := Ddr3State.RST_WAIT
  }

  // Feed read data out (128 bits), de-rotated by the locked training rotation.
  // When bestRot != 0, beats j < bestRot (newest FIFO slots 8-bestRot..7) arrive one pclk
  // earlier than beats j >= bestRot (oldest FIFO slots 0..7-bestRot) during streamed reads,
  // so we combine dqPrevVec (previous pclk) with live dqVec.
  val dqVec = Vec(io.phy.dq_in(0), io.phy.dq_in(1), io.phy.dq_in(2), io.phy.dq_in(3),
                  io.phy.dq_in(4), io.phy.dq_in(5), io.phy.dq_in(6), io.phy.dq_in(7))
  val dqPrevVec = Vec((0 until 8).map(j => RegNext(io.phy.dq_in(j)) init(0)))
  // Select previous vs current pclk per raw slot before rotating (slot s needs
  // dqPrevVec when (s + bestRot) >= 8, i.e. bestRot >= (8 - s)). Then use a
  // 3-stage barrel shifter (1, 2, 4 slots) instead of two 8-to-1 128-bit muxes.
  val selVec = Vec((0 until 8).map { s =>
    if (s == 0) dqVec(0)
    else Mux(bestRot >= U(8 - s, 3 bits), dqPrevVec(s), dqVec(s))
  })
  val rotS0 = Vec((0 until 8).map(j => Mux(bestRot(0), selVec((j + 7) & 7), selVec(j))))
  val rotS1 = Vec((0 until 8).map(j => Mux(bestRot(1), rotS0((j + 6) & 7), rotS0(j))))
  val rdataVec = Vec((0 until 8).map(j => Mux(bestRot(2), rotS1((j + 4) & 7), rotS1(j))))
  io.rsp.valid := data_ready
  io.rsp.rdata := (rdataVec(7) ## rdataVec(6) ## rdataVec(5) ## rdataVec(4) ##
                   rdataVec(3) ## rdataVec(2) ## rdataVec(1) ## rdataVec(0))

  // Connect control ports to PHY
  io.phy.dqs_hold     := dqs_hold
  if (!config.isSimulation) {
    io.phy.dqs_hold_hi := dqs_hold_hi
  }
  io.phy.wstep        := wstep
  // RLOADN rule (load-bearing, see sweep): track (low) before any sweep and
  // during anchor windows, hold (high) everywhere else -- from the first
  // anchor through functional traffic, so the winner is never dropped. The
  // anchor-base scan holds too (its surveys run at held bases).
  io.phy.rloadn := False
  io.phy.rmove  := False
  io.phy.rdir   := False
  io.phy.rclkpos      := rclkpos
  io.phy.rclksel      := rclksel
  if (config.isSimulation) {
    io.phy.dqs_read := dqs_read
  } else {
    io.phy.dqs_read    := B(4 bits, default -> dqs_read_lo)
    io.phy.dqs_read_hi := B(4 bits, default -> dqs_read_hi)
  }
  io.phy.dq_out       := dq_out
  io.phy.dq_oen       := dq_oen
  io.phy.dqs_out      := dqs_out
  io.phy.dqs_oen      := dqs_oen
  io.phy.dm_out       := dm_out
  io.phy.nRAS         := nRAS
  io.phy.nCAS         := nCAS
  io.phy.nWE          := nWE
  io.phy.A            := A
  io.phy.BA           := BA
  io.phy.CKE          := CKE
  io.phy.resetn_delay := resetn_delay
  if (!config.isSimulation) {
    io.phy.wser_rst := wser_rst
  }

  // Status outputs. The set condition is gated by both resets: Spinal emits
  // the domain reset first in the always block, so an unguarded set would
  // override a coincident reset (formal P5 caught exactly this).
  when(io.phy.rst_lock_n && !ClockDomain.current.isResetActive && !busy && (state === Ddr3State.IDLE) && wlevel_done && rcalib_done) {
    init_done_latched := True
  }
  io.init_done        := init_done_latched
  io.write_level_done := wlevel_done
  io.read_calib_done  := rcalib_done
  io.wstep            := wstep
  io.rclkpos          := rclkpos
  io.rclksel          := rclksel
  io.best_rot         := bestRot
  io.best_score       := bestCnt
  io.dbg_state        := state.asBits
  if (config.enableDebug) {
    io.dbg_cal := dbg_wlWstep ## dbg_wlFlags ## B"1'b0" ## wrMode.asBits ## B"12'hFFF" ## dbg_missMask
    io.dbg_wsweep := 0
  } else {
    io.dbg_cal    := 0
    io.dbg_wsweep := 0
  }

  Ddr3FormalProps.bind(this)
}
