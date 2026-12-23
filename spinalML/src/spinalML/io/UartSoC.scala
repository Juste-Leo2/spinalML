// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.nn.Accelerator
import spinalML.dtypes.FloatML
import spinalML.Target

/**
 * UART SoC top: Accelerator + AxiReadMem + UartBridge + UartRx/UartTx,
 * mirroring the reference top.v (reset_n inverted, 27 MHz @ 115200 baud).
 *
 * Ports: clk (global), reset_n (active low), uart_rx, uart_tx.
 * Inference: host pre-loads image/weights with 'W', programs CSR (0x00 start
 * / 0x08 image base / 0x0C weights base), then 'R' drains outCount logits
 * (FP8: {sign, exponent, mantissa}) — see docs/uart_bridge.md.
 */
class UartSoC[T <: Data](
  val acceleratorFactory: () => Accelerator[T],
  val clkFreq: BigInt = 27000000,
  val baudRate: BigInt = 115200,
  val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4),
  val memoryWords: Int = 4096,
  val imgBase: Int    = 0x10000,
  val weightBase: Int = 0x20000,
  // DDR plumbing: the SoC `target` selects the default memory implementation,
  // while `acceleratorFactory` independently carries `Accelerator.target`
  // into `Sequential` — keep both consistent by hand (e.g. ASIC SoC +
  // Accelerator(Target.ASIC(...))). MemorySpec will one day build both from
  // a single descriptor instead of two defaults. No strict require here:
  // existing tops elaborate with the Simulation default inside FPGA/ASIC
  // SoCs in unit tests.
  val memoryAdapterFactory: Option[(Axi4Config) => spinalML.memory.MemoryAdapter] = None,
  val outCount: Int   = 10,
  val version: Int    = 0x01,
  val target: Target  = Target.FPGA(),
  val externalDram: Boolean = false,
  val enableDiagProbes: Boolean = false,
  val pllInClkFreq: Option[BigInt] = None,
  val pllDevice: String = "GW2A-18C"
) extends Component {
  val io = new Bundle {
    val resetN = in(Bool())
    val uartRx = in(Bool())
    val uartTx = out(Bool())
    val ddrMaster = externalDram generate master(Axi4(axiConfig))
  }

  // Optional host PLL when running standalone FPGA builds above the board crystal frequency.
  val useHostPll = !target.isAsic && pllInClkFreq.exists(_ != clkFreq)
  val hostPll = if (useHostPll) {
    val pll = new GowinHostPll(inHz = pllInClkFreq.get, outHz = clkFreq, device = pllDevice)
    pll.io.clkin := ClockDomain.current.readClockWire
    pll
  } else null
  val socClock = if (useHostPll) hostPll.io.clkout else clockDomain.clock

  // Power-On Reset: on FPGA, bitstream boot initialization without creating any external reset port.
  // On ASIC, resetKind = BOOT does not exist; external active-low reset directly drives the chip.
  val rawReset = if (!target.isAsic) {
    val bootClockDomain = ClockDomain(
      clock = clockDomain.clock,
      config = ClockDomainConfig(resetKind = BOOT)
    )
    val porActive = new ClockingArea(bootClockDomain) {
      val counter = Reg(UInt(8 bits)) init(0)
      val active = counter =/= 255
      when(active) {
        counter := counter + 1
      }
    }.active
    val pllUnlock = if (useHostPll) !hostPll.io.lock else False
    porActive || !io.resetN || pllUnlock
  } else {
    !io.resetN
  }

  val reset = if (useHostPll) {
    PllResetSync(socClock = socClock, rawReset = rawReset).syncReset
  } else {
    rawReset
  }

  val cd = ClockDomain(
    clock = socClock,
    reset = reset,
    config = ClockDomainConfig(resetKind = SYNC, resetActiveLevel = HIGH)
  )

  val soc = new ClockingArea(cd) {
    val acc = acceleratorFactory()

    // The UART 'R' reply carries one byte per logit (documented FP8/INT8
    // protocol). Fail loudly for wider element types instead of a cryptic
    // WIDTH MISMATCH deep inside the serializer below.
    // TODO(multi-byte-logits): support BF16/FP16 outputs by serializing
    //   bytesPerElem bytes per element in the R reply — this changes the
    //   protocol (UartBridge byte counting, uart_host.read_logits).
    val outElemBits = acc.io.outStream.stream.payload(0).getBitsWidth
    require(outElemBits == 8,
      s"UartSoC only serializes 8-bit output elements over UART (got $outElemBits bits) — see docs/uart_bridge.md and the multi-byte-logits TODO")

    val rx = new UartRx(clkFreq, baudRate)
    val tx = new UartTx(clkFreq, baudRate)
    val mem = memoryAdapterFactory match {
      case Some(factory) => factory(axiConfig)
      case None =>
        if (externalDram) new spinalML.memory.DdrAdapter(axiConfig, imgBase, weightBase)
        else if (target.isAsic) new spinalML.memory.SramAsicAdapter(axiConfig, memoryWords, imgBase, weightBase)
        else new spinalML.memory.BramAdapter(axiConfig, memoryWords, imgBase, weightBase)
    }
    if (externalDram) {
      mem match {
        case d: spinalML.memory.DdrAdapter =>
          UartSoC.quiesceAxiMasterWhenReset(d.extIo.ddrMaster, io.ddrMaster, reset)
        case _ =>
          throw new IllegalArgumentException(
            "UartSoC(externalDram = true) requires memoryAdapterFactory to return a DdrAdapter"
          )
      }
    }
    val bridge = new UartBridge(
      outCount = outCount,
      wordWidth = axiConfig.dataWidth,
      version = version,
      enableMemDump = externalDram
    )

    // Control bus: bridge (master) <-> accelerator AXI-lite slave
    bridge.io.csr <> acc.io.ctrlBus

    // Temporary diagnostic probes (read via 'D' at 0xF000_0000..0xF000_0020).
    // Disabled by default: tapping acc.io.axiMaster.ar adds carry + routing onto io_pclk.
    val diagProbes = enableDiagProbes generate new Area {
      val probeStartPulse = bridge.io.csr.aw.fire && (bridge.io.csr.aw.payload.addr === 0)
      val pArFireCnt      = Reg(UInt(16 bits)) init 0
      val pRFireCnt       = Reg(UInt(16 bits)) init 0
      val pRLastCnt       = Reg(UInt(16 bits)) init 0
      val pExpBeats       = Reg(UInt(16 bits)) init 0
      val pAccOutCnt      = Reg(UInt(8 bits))  init 0
      val pBridgeOutCnt   = Reg(UInt(8 bits))  init 0
      val pBusyCycles     = Reg(UInt(16 bits)) init 0
      val pRDataHash      = Reg(Bits(64 bits)) init 0
      val pLastRData      = Reg(Bits(64 bits)) init 0
      val pAccOutByte0    = Reg(Bits(8 bits))  init 0
      val pAccOutByte1    = Reg(Bits(8 bits))  init 0
      val pBridgeByte0    = Reg(Bits(8 bits))  init 0
      val pBridgeByte1    = Reg(Bits(8 bits))  init 0
      val pFirstAr        = Reg(Bits(32 bits)) init 0
      val pLastAr         = Reg(Bits(32 bits)) init 0
      val pFirstArSeen    = RegInit(False)

      when(probeStartPulse) {
        pArFireCnt    := 0
        pRFireCnt     := 0
        pRLastCnt     := 0
        pExpBeats     := 0
        pAccOutCnt    := 0
        pBridgeOutCnt := 0
        pBusyCycles   := 0
        pRDataHash    := 0
        pLastRData    := 0
        pAccOutByte0  := 0
        pAccOutByte1  := 0
        pBridgeByte0  := 0
        pBridgeByte1  := 0
        pFirstAr      := 0
        pLastAr       := 0
        pFirstArSeen  := False
      } otherwise {
        when(acc.io.busy && pBusyCycles =/= 0xFFFF) {
          pBusyCycles := pBusyCycles + 1
        }
        when(acc.io.axiMaster.ar.fire) {
          pArFireCnt := pArFireCnt + 1
          pExpBeats  := pExpBeats + (acc.io.axiMaster.ar.payload.len.resize(16) + 1)
          val packedAr = acc.io.axiMaster.ar.payload.addr(23 downto 0).asBits ## acc.io.axiMaster.ar.payload.len.asBits
          when(!pFirstArSeen) {
            pFirstAr     := packedAr
            pFirstArSeen := True
          }
          pLastAr := packedAr
        }
        when(acc.io.axiMaster.r.fire) {
          pRFireCnt := pRFireCnt + 1
          when(acc.io.axiMaster.r.payload.last) {
            pRLastCnt := pRLastCnt + 1
          }
          val rData64 = acc.io.axiMaster.r.payload.data.resize(64)
          pRDataHash := pRDataHash.rotateLeft(1) ^ rData64
          pLastRData := rData64
        }
        when(acc.io.outStream.stream.fire) {
          pAccOutCnt := pAccOutCnt + 1
          val b0 = acc.io.outStream.stream.payload(0).asBits.resize(8)
          when(pAccOutCnt === 0) { pAccOutByte0 := b0 }
          when(pAccOutCnt === 1) { pAccOutByte1 := b0 }
        }
        when(bridge.io.outStream.fire) {
          pBridgeOutCnt := pBridgeOutCnt + 1
          when(pBridgeOutCnt === 0) { pBridgeByte0 := bridge.io.outStream.payload }
          when(pBridgeOutCnt === 1) { pBridgeByte1 := bridge.io.outStream.payload }
        }
      }

      val probeWord0 = pBridgeOutCnt.asBits ## pAccOutCnt.asBits ## pRLastCnt.asBits ## pRFireCnt.asBits ## pArFireCnt.asBits
      val probeWord1 = pRDataHash
      val probeWord2 = pBusyCycles.asBits ## pExpBeats.asBits ## pBridgeByte1 ## pBridgeByte0 ## pAccOutByte1 ## pAccOutByte0
      val probeWord3 = pLastRData
      val probeWord4 = pLastAr ## pFirstAr
    }

    // AXI master: accelerator <-> internal memory (read path + write-back)
    if (externalDram) {
      val dbgReadActive = RegInit(False)
      val probeRspValid = RegInit(False)
      val probeRspData  = Reg(Bits(64 bits)) init 0
      val isProbeAddr   = bridge.io.dbgMemReq.payload(31 downto 28) === U"1111"

      when(probeRspValid) { probeRspValid := False }

      bridge.io.dbgMemReq.ready := Mux(
        isProbeAddr,
        !probeRspValid,
        !dbgReadActive && !acc.io.axiMaster.ar.valid && mem.io.axi.ar.ready
      )
      when(bridge.io.dbgMemReq.fire) {
        when(isProbeAddr) {
          probeRspValid := True
          if (enableDiagProbes) {
            switch(bridge.io.dbgMemReq.payload(7 downto 3)) {
              is(0) { probeRspData := diagProbes.probeWord0 }
              is(1) { probeRspData := diagProbes.probeWord1 }
              is(2) { probeRspData := diagProbes.probeWord2 }
              is(3) { probeRspData := diagProbes.probeWord3 }
              is(4) { probeRspData := diagProbes.probeWord4 }
              default { probeRspData := B"64'hDEAD_BEEF_CAFE_BABE" }
            }
          } else {
            probeRspData := B"64'hDEAD_BEEF_CAFE_BABE"
          }
        } otherwise {
          dbgReadActive := True
        }
      }
      when(dbgReadActive && mem.io.axi.r.fire && mem.io.axi.r.payload.last) {
        dbgReadActive := False
      }

      mem.io.axi.ar.valid := acc.io.axiMaster.ar.valid || (!dbgReadActive && bridge.io.dbgMemReq.valid && !isProbeAddr)
      mem.io.axi.ar.payload.assignAllByName(acc.io.axiMaster.ar.payload)
      when(!acc.io.axiMaster.ar.valid && !dbgReadActive && bridge.io.dbgMemReq.valid && !isProbeAddr) {
        mem.io.axi.ar.payload.addr   := bridge.io.dbgMemReq.payload.resized
        mem.io.axi.ar.payload.id     := 0
        mem.io.axi.ar.payload.len    := 0
        mem.io.axi.ar.payload.size   := log2Up(axiConfig.dataWidth / 8)
        mem.io.axi.ar.payload.burst  := B"01"
        mem.io.axi.ar.payload.lock   := 0
        mem.io.axi.ar.payload.cache  := 0
        mem.io.axi.ar.payload.prot   := 0
        mem.io.axi.ar.payload.qos    := 0
        mem.io.axi.ar.payload.region := 0
      }
      acc.io.axiMaster.ar.ready := mem.io.axi.ar.ready

      bridge.io.dbgMemRsp.valid   := probeRspValid || (dbgReadActive && mem.io.axi.r.valid)
      bridge.io.dbgMemRsp.payload := Mux(probeRspValid, probeRspData.resized, mem.io.axi.r.payload.data)
      acc.io.axiMaster.r.valid    := !dbgReadActive && mem.io.axi.r.valid
      acc.io.axiMaster.r.payload  := mem.io.axi.r.payload
      mem.io.axi.r.ready          := Mux(dbgReadActive, True, acc.io.axiMaster.r.ready)
    } else {
      mem.io.axi.ar <> acc.io.axiMaster.ar
      mem.io.axi.r  <> acc.io.axiMaster.r
    }
    mem.io.axi.aw <> acc.io.axiMaster.aw
    mem.io.axi.w  <> acc.io.axiMaster.w
    mem.io.axi.b  <> acc.io.axiMaster.b

    // BRAM write port
    mem.io.wrEnable := bridge.io.wrEnable
    mem.io.wrAddr   := bridge.io.wrAddr
    mem.io.wrData   := bridge.io.wrData
    mem.io.wrStrb   := bridge.io.wrStrb

    // UART wiring (1-cycle pulse handshake, mirror of top.v)
    rx.io.rx := io.uartRx
    bridge.io.rx.valid  := rx.io.valid
    bridge.io.rx.payload := rx.io.data
    tx.io.start := bridge.io.tx.valid
    tx.io.data  := bridge.io.tx.payload
    bridge.io.tx.ready := tx.io.ready
    io.uartTx := tx.io.tx

    // Output stream: one FP8 byte per logit (handles lanes >= 1 with sequential deserialization)
    val outLanes = acc.io.outStream.lanes
    def toByte(elem: Data): Bits = elem match {
      case f: FloatML => (f.sign ## f.exponent ## f.mantissa).asBits
      case b          => b.asBits.resize(8)
    }

    if (outLanes == 1) {
      val outByte = toByte(acc.io.outStream.stream.payload(0))
      bridge.io.outStream.valid := acc.io.outStream.stream.valid
      bridge.io.outStream.payload := outByte
      acc.io.outStream.stream.ready := bridge.io.outStream.ready
    } else {
      val laneIdx = Reg(UInt(log2Up(outLanes) bits)) init 0
      val outBytes = Vec(Bits(8 bits), outLanes)
      for (i <- 0 until outLanes) {
        outBytes(i) := toByte(acc.io.outStream.stream.payload(i))
      }
      bridge.io.outStream.valid := acc.io.outStream.stream.valid
      bridge.io.outStream.payload := outBytes(laneIdx)

      when(bridge.io.outStream.fire) {
        when(laneIdx === U(outLanes - 1, log2Up(outLanes) bits)) {
          laneIdx := 0
        } otherwise {
          laneIdx := laneIdx + 1
        }
      }
      acc.io.outStream.stream.ready := bridge.io.outStream.ready && (laneIdx === U(outLanes - 1, log2Up(outLanes) bits))
    }

    // Status sources
    bridge.io.statusArValid := acc.io.axiMaster.ar.valid
    bridge.io.statusRValid  := acc.io.axiMaster.r.valid
    bridge.io.accBusy := acc.io.busy
    bridge.io.accDone := acc.io.done
  }
}

object UartSoC {
  /**
   * Connects an internal `Axi4` master in a synchronous-reset domain to an external
   * `Axi4` port and quiesces every valid/ready handshake while `reset` is asserted.
   */
  def quiesceAxiMasterWhenReset(inner: Axi4, outer: Axi4, reset: Bool): Unit = {
    outer <> inner
    when(reset) {
      outer.aw.valid := False
      outer.w.valid  := False
      outer.ar.valid := False
      outer.b.ready  := False
      outer.r.ready  := False
      inner.aw.ready := False
      inner.w.ready  := False
      inner.ar.ready := False
      inner.b.valid  := False
      inner.r.valid  := False
    }
  }
}
