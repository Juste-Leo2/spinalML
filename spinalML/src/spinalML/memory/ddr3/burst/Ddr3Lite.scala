package ddr3

import spinal.core._
import spinal.lib._

/**
 * Lite Stream-Burst DDR3 Controller for Tang Primer 20K.
 * Assembles Ddr3BurstBridge + Ddr3Controller (FSM + GowinDdr3Phy) in a single
 * pclk domain without AXI4 / Axi4CC overhead.
 */
class Ddr3Lite(
  val burstConfig: MemBurstConfig = MemBurstConfig(),
  val config: Ddr3Config = Ddr3Config(),
  val rdFifoDepth: Int = 32
) extends Component {
  val io = new Bundle {
    val pclk    = in Bool()
    val fclk    = in Bool()
    val ck      = in Bool()
    val resetn  = in Bool()

    val bus     = slave(DdrBurstPort(burstConfig))
    val busy    = out Bool()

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

    val pad     = master(Ddr3Pins(config.rowWidth, config.bankWidth))
  }

  val coreDomain = ClockDomain(
    clock = io.pclk,
    reset = !io.resetn,
    config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)
  )

  val area = new ClockingArea(coreDomain) {
    val bridge = new Ddr3BurstBridge(burstConfig, config, rdFifoDepth)
    val ctrl   = new Ddr3Controller(config)

    ctrl.io.pclk   := io.pclk
    ctrl.io.fclk   := io.fclk
    ctrl.io.ck     := io.ck
    ctrl.io.resetn := io.resetn

    io.pad <> ctrl.io.pad

    bridge.io.bus       <> io.bus
    bridge.io.init_done := ctrl.io.init_done
    io.busy             := bridge.io.busy

    ctrl.io.req <> bridge.io.req
    bridge.io.rsp <> ctrl.io.rsp

    io.init_done        := ctrl.io.init_done
    io.write_level_done := ctrl.io.write_level_done
    io.read_calib_done  := ctrl.io.read_calib_done
    io.wstep            := ctrl.io.wstep
    io.rclkpos          := ctrl.io.rclkpos
    io.rclksel          := ctrl.io.rclksel
    io.best_rot         := ctrl.io.best_rot
    io.best_score       := ctrl.io.best_score
    io.dbg_state        := ctrl.io.dbg_state
    io.dbg_cal          := ctrl.io.dbg_cal
    io.dbg_wsweep       := ctrl.io.dbg_wsweep
  }
}

object Ddr3Lite {
  def defaultBurstConfig(
    wordBits: Int  = 128,
    addrBits: Int  = 27,
    countBits: Int = 16
  ): MemBurstConfig = MemBurstConfig(
    wordBits  = wordBits,
    addrBits  = addrBits,
    countBits = countBits
  )
}
