package ddr3

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._

/**
 * Compact 128-bit AXI4 -> DdrBurstPort bridge.
 *
 * Keeps a strict command order across `burst.cmd` (write bursts serialize
 * `AW` + `W` + `B` before any new `AW` or `AR`) with zero internal data FIFOs
 * and full byte-level `wstrb` pass-through.
 */
class Axi4ToDdrBurst(
  val axiConfig: Axi4Config,
  val burstConfig: MemBurstConfig = Ddr3Lite.defaultBurstConfig(),
  val rMetaDepth: Int = 8
) extends Component {
  require(axiConfig.dataWidth == burstConfig.wordBits,
    s"Axi4ToDdrBurst requires matching widths (axi=${axiConfig.dataWidth}, burst=${burstConfig.wordBits})")
  require(isPow2(rMetaDepth) && rMetaDepth >= 2, s"rMetaDepth must be power of 2 >= 2, got $rMetaDepth")

  val io = new Bundle {
    val axi   = slave(Axi4(axiConfig))
    val burst = master(DdrBurstPort(burstConfig))
  }

  private val wordShift = log2Up(burstConfig.bytePerWord)

  case class RMeta() extends Bundle {
    val id    = UInt(axiConfig.idWidth bits)
    val beats = UInt(axiConfig.lenWidth + 1 bits)
  }
  val rMetaFifo = new DistLowLatencyFifo(RMeta(), rMetaDepth)

  val wrActive = RegInit(False)
  val wrWaitB  = RegInit(False)
  val wrIdReg  = Reg(UInt(axiConfig.idWidth bits)) init(0)

  val canAcceptCmd = !wrActive && !wrWaitB
  val takeWrite    = io.axi.aw.valid

  io.axi.aw.ready := canAcceptCmd && io.burst.cmd.ready
  io.axi.ar.ready := canAcceptCmd && io.burst.cmd.ready && !io.axi.aw.valid && rMetaFifo.io.push.ready

  io.burst.cmd.valid := canAcceptCmd && (io.axi.aw.valid || (io.axi.ar.valid && rMetaFifo.io.push.ready))
  io.burst.cmd.write := takeWrite
  io.burst.cmd.addr  := (Mux(takeWrite, io.axi.aw.addr, io.axi.ar.addr) >> wordShift).resized
  io.burst.cmd.count := (Mux(takeWrite, io.axi.aw.len, io.axi.ar.len) +^ 1).resized

  when(io.axi.aw.fire) {
    wrActive := True
    wrIdReg  := io.axi.aw.id
  }

  // Write data pass-through
  io.axi.w.ready               := wrActive && io.burst.wdata.ready
  io.burst.wdata.valid         := wrActive && io.axi.w.valid
  io.burst.wdata.payload.data  := io.axi.w.data
  io.burst.wdata.payload.strb  := io.axi.w.strb

  when(io.axi.w.fire && io.axi.w.last) {
    wrActive := False
    wrWaitB  := True
  }

  // Write response
  io.axi.b.valid := wrWaitB
  io.axi.b.id    := wrIdReg
  io.axi.b.resp  := B"00"
  when(io.axi.b.fire) {
    wrWaitB := False
  }

  // Read metadata FIFO + response demux
  rMetaFifo.io.push.valid         := io.axi.ar.fire
  rMetaFifo.io.push.payload.id    := io.axi.ar.id
  rMetaFifo.io.push.payload.beats := (io.axi.ar.len +^ 1)

  val rBeatActive = RegInit(False)
  val rBeatsLeft  = Reg(UInt(axiConfig.lenWidth + 1 bits)) init(0)
  val curRBeats   = rBeatActive ? rBeatsLeft | rMetaFifo.io.pop.payload.beats

  io.axi.r.valid         := io.burst.rdata.valid && rMetaFifo.io.pop.valid
  io.axi.r.data          := io.burst.rdata.payload
  io.axi.r.id            := rMetaFifo.io.pop.payload.id
  io.axi.r.resp          := B"00"
  io.axi.r.last          := (curRBeats === 1)
  io.burst.rdata.ready   := io.axi.r.ready && rMetaFifo.io.pop.valid
  rMetaFifo.io.pop.ready := io.axi.r.fire && (curRBeats === 1)

  when(io.axi.r.fire) {
    when(curRBeats === 1) {
      rBeatActive := False
    } otherwise {
      rBeatActive := True
      rBeatsLeft  := curRBeats - 1
    }
  }
}
