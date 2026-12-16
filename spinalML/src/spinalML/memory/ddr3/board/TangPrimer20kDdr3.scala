package ddr3

import spinal.core._
import spinal.lib._

/**
 * Plug-and-play Lite DDR3 subsystem for Tang Primer 20K (Gowin GW2A-LV18PG256C8/I7).
 *
 * Includes:
 * - Gowin_rPLL (27 MHz oscillator -> 303.75 MHz DDR3 clock + 90-deg CK + 75.9375 MHz system pclk)
 * - Autonomous 65535-cycle Power-On-Reset counter gated with PLL lock and sys_resetn
 * - Ddr3Lite controller exposing a parameterized `DdrBurstPort` (default 128-bit native burst)
 */
class TangPrimer20kDdr3(
  val burstConfig: MemBurstConfig = Ddr3Lite.defaultBurstConfig(),
  val config: Ddr3Config = Ddr3Config.tangPrimer20k(),
  val rdFifoDepth: Int = 32
) extends Component {
  val io = new Bundle {
    val sys_clk    = in Bool()
    val sys_resetn = in Bool()

    val clk_out    = out Bool()
    val rstn_out   = out Bool()
    val pll_lock   = out Bool()
    val init_done  = out Bool()
    val busy       = out Bool()
    val status     = out(Ddr3Status())

    val bus        = slave(DdrBurstPort(burstConfig))

    val pad        = master(Ddr3Pins(config.rowWidth, config.bankWidth))
  }

  // 1. Gowin rPLL
  val pll = new Gowin_rPLL()
  pll.io.clkin := io.sys_clk

  val fclk    = pll.io.clkout   // ~303.75 MHz fast DDR clock
  val ck      = pll.io.clkoutp  // ~303.75 MHz 90-degree clock
  val pclk    = pll.io.clkoutd  // ~75.9375 MHz primary controller clock
  val pllLock = pll.io.lock

  // 2. Autonomous Power-On-Reset (POR) counter in pclk domain
  val porDomain = ClockDomain(
    clock  = pclk,
    config = ClockDomainConfig(resetKind = BOOT)
  )
  val porDone = porDomain {
    val cnt = Reg(UInt(16 bits)) init(0)
    when(pllLock && cnt =/= 65535) {
      cnt := cnt + 1
    } elsewhen(!pllLock) {
      cnt := 0
    }
    cnt === 65535
  }

  val globalResetn = io.sys_resetn & porDone

  io.clk_out  := pclk
  io.rstn_out := globalResetn
  io.pll_lock := pllLock

  /** ClockDomain ready to wrap host logic synchronous with the DDR3 controller (75.94 MHz). */
  val controllerClockDomain = ClockDomain(
    clock  = pclk,
    reset  = !globalResetn,
    config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)
  )

  // 3. Lite Stream-Burst DDR3 Controller
  val ddr3 = new Ddr3Lite(burstConfig, config, rdFifoDepth)
  ddr3.io.pclk   := pclk
  ddr3.io.fclk   := fclk
  ddr3.io.ck     := ck
  ddr3.io.resetn := globalResetn

  ddr3.io.bus <> io.bus
  io.busy     := ddr3.io.busy
  io.pad      <> ddr3.io.pad

  io.init_done               := ddr3.io.init_done
  io.status.init_done        := ddr3.io.init_done
  io.status.write_level_done := ddr3.io.write_level_done
  io.status.read_calib_done  := ddr3.io.read_calib_done
  io.status.wstep            := ddr3.io.wstep
  io.status.rclkpos          := ddr3.io.rclkpos
  io.status.rclksel          := ddr3.io.rclksel
  io.status.best_rot         := ddr3.io.best_rot
  io.status.best_score       := ddr3.io.best_score
  io.status.dbg_state        := ddr3.io.dbg_state
  io.status.dbg_cal          := ddr3.io.dbg_cal
  io.status.dbg_wsweep       := ddr3.io.dbg_wsweep
}

object TangPrimer20kDdr3 {
  def apply(
    wordBits: Int = 128,
    addrBits: Int = 27,
    countBits: Int = 16,
    config: Ddr3Config = Ddr3Config.tangPrimer20k(),
    rdFifoDepth: Int = 32
  ): TangPrimer20kDdr3 = {
    new TangPrimer20kDdr3(
      burstConfig = MemBurstConfig(wordBits, addrBits, countBits),
      config = config,
      rdFifoDepth = rdFifoDepth
    )
  }
}
