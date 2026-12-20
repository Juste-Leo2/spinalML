// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import ddr3._
import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.Target
import spinalML.memory.{DdrAdapter, FenceConfig}
import spinalML.nn.Accelerator

/**
 * Layer-3 Board SoC top for Tang Primer 20K (Gowin GW2A-LV18PG256C8/I7) with DDR3 SDRAM.
 *
 * Wraps:
 * - `TangPrimer20kDdr3` (Gowin_rPLL 303.75 MHz / 75.94 MHz + POR + Ddr3Lite burst controller)
 * - `UartSoC` with `DdrAdapter` (`externalDram = true`)
 *
 * With `useAsyncAxiClock = true` and `useHostPll = true` (default), the Accelerator + UART SoC
 * run in a dedicated 54.00 MHz `Gowin_HostPll` clock domain and cross to the 75.94 MHz DDR3
 * controller via `Axi4ToDdrBurst` + `StreamFifoCC`, keeping `Ddr3Lite` isolated at ~100 MHz
 * PnR Fmax while preserving comfortable SoC timing slack and holding `UartSoC` in reset until
 * both PLLs lock and DDR3 calibration (`init_done`) finishes. Setting `useHostPll = false` falls
 * back to `sys_clk` (`clkFreq`), and `useAsyncAxiClock = false` runs synchronously on `pclk`.
 * Physical port names and instance hierarchy (`ddr3.*`) match
 * `boards/constraints/tang-primer-20k-ddr3.cst` and `.sdc`.
 */
class TangPrimer20kDdr3SoC[T <: Data](
  val acceleratorFactory: () => Accelerator[T],
  val clkFreq: BigInt = 27000000,
  val baudRate: BigInt = 115200,
  val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4),
  val imgBase: Int = 0x10000,
  val weightBase: Int = 0x20000,
  val outCount: Int = 10,
  val version: Int = 0x01,
  val ddrConfig: Ddr3Config = Ddr3Config.tangPrimer20k(),
  val useAsyncAxiClock: Boolean = true,
  val fence: FenceConfig = FenceConfig.strictDram,
  val useHostPll: Boolean = true,
  val enableDiagProbes: Boolean = false
) extends Component {
  noIoPrefix()

  val io = new Bundle {
    val sys_clk    = in Bool()
    val sys_resetn = in Bool()

    val uart_rxp   = in Bool()
    val uart_txp   = out Bool()

    // Active-low status LEDs: [0]=pll_lock, [1]=init_done, [2]=write_level_done, [3]=read_calib_done
    val led        = out Bits(8 bits)

    // Physical DDR3 pins matching tang-primer-20k-ddr3.cst
    val DDR3_DQ     = inout(Analog(Bits(16 bits)))
    val DDR3_DQS    = inout(Analog(Bits(2 bits)))
    val DDR3_DM     = out Bits(2 bits)
    val DDR3_A      = out Bits(ddrConfig.rowWidth bits)
    val DDR3_BA     = out Bits(ddrConfig.bankWidth bits)
    val DDR3_nRAS   = out Bool()
    val DDR3_nCAS   = out Bool()
    val DDR3_nWE    = out Bool()
    val DDR3_nCS    = out Bool()
    val DDR3_CK     = out Bool()
    val DDR3_CKE    = out Bool()
    val DDR3_nRESET = out Bool()
    val DDR3_ODT    = out Bool()
  }

  val hostPll = if (useAsyncAxiClock && useHostPll) {
    val pll = new Gowin_HostPll()
    pll.io.clkin := io.sys_clk
    pll
  } else null

  val asyncClock = if (!useAsyncAxiClock) null
                   else if (useHostPll) hostPll.io.clkout
                   else io.sys_clk
  val asyncFreqHz = if (!useAsyncAxiClock) BigInt(ddrConfig.pclkHz)
                    else if (useHostPll) BigInt(40500000)
                    else clkFreq

  val asyncReset = if (useAsyncAxiClock) Bool() else null
  val asyncHostDomain = if (useAsyncAxiClock) {
    ClockDomain(
      clock  = asyncClock,
      reset  = asyncReset,
      config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)
    )
  } else null

  val burstConfig = Ddr3Lite.defaultBurstConfig(wordBits = axiConfig.dataWidth)

  // Keep instance name `ddr3` to match CLOCK_LOC and SDC hierarchical net paths.
  val ddr3 = new TangPrimer20kDdr3(
    burstConfig = burstConfig,
    config      = ddrConfig,
    rdFifoDepth = 32
  )
  ddr3.io.sys_clk    := io.sys_clk
  ddr3.io.sys_resetn := io.sys_resetn
  if (useAsyncAxiClock) {
    asyncReset := (if (useHostPll) !(ddr3.io.rstn_out && hostPll.io.lock) else !ddr3.io.rstn_out)
  }

  io.DDR3_DQ     <> ddr3.io.pad.DDR3_DQ
  io.DDR3_DQS    <> ddr3.io.pad.DDR3_DQS
  io.DDR3_DM     := ddr3.io.pad.DDR3_DM
  io.DDR3_A      := ddr3.io.pad.DDR3_A
  io.DDR3_BA     := ddr3.io.pad.DDR3_BA
  io.DDR3_nRAS   := ddr3.io.pad.DDR3_nRAS
  io.DDR3_nCAS   := ddr3.io.pad.DDR3_nCAS
  io.DDR3_nWE    := ddr3.io.pad.DDR3_nWE
  io.DDR3_nCS    := ddr3.io.pad.DDR3_nCS
  io.DDR3_CK     := ddr3.io.pad.DDR3_CK
  io.DDR3_CKE    := ddr3.io.pad.DDR3_CKE
  io.DDR3_nRESET := ddr3.io.pad.DDR3_nRESET
  io.DDR3_ODT    := ddr3.io.pad.DDR3_ODT

  val hostClockDomain = if (useAsyncAxiClock) asyncHostDomain else ddr3.controllerClockDomain
  val hostFreqHz      = if (useAsyncAxiClock) asyncFreqHz else BigInt(ddrConfig.pclkHz)

  val socArea = new ClockingArea(hostClockDomain) {
    val initReady = if (useAsyncAxiClock) BufferCC(ddr3.io.init_done, False) else ddr3.io.init_done
    val soc = new UartSoC(
      acceleratorFactory   = acceleratorFactory,
      clkFreq              = hostFreqHz,
      baudRate             = baudRate,
      axiConfig            = axiConfig,
      memoryWords          = 0,
      imgBase              = imgBase,
      weightBase           = weightBase,
      memoryAdapterFactory = Some((cfg: Axi4Config) =>
        new DdrAdapter(cfg, imgBase = imgBase, weightBase = weightBase, fence = fence)
      ),
      outCount             = outCount,
      version              = version,
      target               = Target.FPGA(),
      externalDram         = true,
      enableDiagProbes     = enableDiagProbes
    )
    // Hold UartSoC in reset until DDR3 calibration completes so early host commands cannot be lost.
    soc.io.resetN := initReady
    soc.io.uartRx := io.uart_rxp
    io.uart_txp   := soc.io.uartTx

    val axiToBurst = new Axi4ToDdrBurst(axiConfig, burstConfig)
    axiToBurst.io.axi <> soc.io.ddrMaster

    if (useAsyncAxiClock) {
      val cmdCc = new StreamFifoCC(
        dataType  = DdrBurstCmd(burstConfig),
        depth     = 4,
        pushClock = hostClockDomain,
        popClock  = ddr3.controllerClockDomain
      )
      cmdCc.io.push   <> axiToBurst.io.burst.cmd
      ddr3.io.bus.cmd <> cmdCc.io.pop

      val wCc = new StreamFifoCC(
        dataType  = DdrBurstWData(burstConfig),
        depth     = 8,
        pushClock = hostClockDomain,
        popClock  = ddr3.controllerClockDomain
      )
      wCc.io.push       <> axiToBurst.io.burst.wdata
      ddr3.io.bus.wdata <> wCc.io.pop

      val rCc = new StreamFifoCC(
        dataType  = Bits(burstConfig.wordBits bits),
        depth     = 8,
        pushClock = ddr3.controllerClockDomain,
        popClock  = hostClockDomain
      )
      rCc.io.push              <> ddr3.io.bus.rdata
      axiToBurst.io.burst.rdata <> rCc.io.pop
    } else {
      ddr3.io.bus <> axiToBurst.io.burst
    }
  }

  io.led(0)          := !ddr3.io.pll_lock
  io.led(1)          := !ddr3.io.status.init_done
  io.led(2)          := !ddr3.io.status.write_level_done
  io.led(3)          := !ddr3.io.status.read_calib_done
  io.led(7 downto 4) := B"4'b1111"
}
