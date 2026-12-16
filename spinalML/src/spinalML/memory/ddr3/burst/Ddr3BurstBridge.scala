package ddr3

import spinal.core._
import spinal.lib._

/**
 * Lightweight Stream-Burst Bridge connecting a parameterized `DdrBurstPort`
 * to the native `Ddr3Controller` (`req` Stream / `rsp` Flow).
 *
 * Replaces the full multi-outstanding AXI4 bridge (4 FIFOs, ID queues, RAW/WAR/WAW
 * tracking) with a compact single-command sequential burst streamer:
 *  - When `burstConfig.wordBits == config.wordBits` (default 128-bit): zero width
 *    conversion overhead, direct 1:1 streaming at full DDR3 open-page throughput.
 *  - When `burstConfig.wordBits < config.wordBits` (e.g. 64/32-bit): packs/unpacks
 *    sub-blocks with exact byte strobes and start/end phase masking.
 *  - When `burstConfig.wordBits > config.wordBits` (e.g. 256-bit): splits/assembles
 *    multiple native DDR3 blocks per user word.
 */
class Ddr3BurstBridge(
  val burstConfig: MemBurstConfig = MemBurstConfig(),
  val config: Ddr3Config = Ddr3Config(),
  val rdFifoDepth: Int = 32
) extends Component {
  require(isPow2(rdFifoDepth) && rdFifoDepth >= 4, s"rdFifoDepth must be a power of 2 >= 4, got $rdFifoDepth")
  val userW = burstConfig.wordBits
  val coreW = config.wordBits
  require(
    userW == coreW || (userW < coreW && coreW % userW == 0) || (userW > coreW && userW % coreW == 0),
    s"Incompatible word widths: burst=$userW vs controller=$coreW"
  )

  val io = new Bundle {
    val bus       = slave(DdrBurstPort(burstConfig))
    val init_done = in Bool()
    val busy      = out Bool()

    val req       = master Stream(Ddr3Req(config))
    val rsp       = slave Flow(Ddr3Rsp(coreW))
  }

  // Registered request pipeline stage keeps controller open-page compare off user critical path
  val outReq = Stream(Ddr3Req(config))
  outReq.s2mPipe().m2sPipe() <> io.req

  val rFifo = new StreamFifo(Bits(coreW bits), rdFifoDepth, forFMax = true)
  rFifo.io.push.valid   := io.rsp.valid
  rFifo.io.push.payload := io.rsp.rdata
  val rPop = rFifo.io.pop.m2sPipe()

  val cntW       = log2Up(rdFifoDepth + 1)
  val rdInFlight = Reg(UInt(cntW bits)) init(0)
  val rdIssued   = outReq.fire && !outReq.write
  val rdRetired  = rPop.fire
  rdInFlight := rdInFlight + rdIssued.asUInt.resize(cntW) - rdRetired.asUInt.resized

  object S extends SpinalEnum {
    val IDLE, WRITE, READ = newElement()
  }
  val state = RegInit(S.IDLE)
  io.busy := (state =/= S.IDLE)

  // Defaults
  io.bus.cmd.ready   := (state === S.IDLE) && io.init_done
  io.bus.wdata.ready := False
  outReq.valid       := False
  outReq.write       := False
  outReq.addr        := 0
  outReq.wdata       := 0
  outReq.wstrb       := B(config.strbWidth bits, default -> True)

  if (userW == coreW) {
    // =========================================================================
    // Native 1:1 width path (zero gearbox overhead)
    // =========================================================================
    val addrReg = Reg(UInt(config.addrWidth bits)) init(0)
    val remReg  = Reg(UInt(burstConfig.countBits bits)) init(0)

    io.bus.rdata <> rPop

    switch(state) {
      is(S.IDLE) {
        when(io.bus.cmd.fire && io.bus.cmd.count =/= 0) {
          addrReg := io.bus.cmd.addr.resized
          remReg  := io.bus.cmd.count
          state   := io.bus.cmd.write ? S.WRITE | S.READ
        }
      }

      is(S.WRITE) {
        outReq.valid       := io.bus.wdata.valid
        outReq.write       := True
        outReq.addr        := addrReg
        outReq.wdata       := io.bus.wdata.payload.data
        outReq.wstrb       := io.bus.wdata.payload.strb
        io.bus.wdata.ready := outReq.ready

        when(outReq.fire) {
          addrReg := addrReg + 1
          remReg  := remReg - 1
          when(remReg === 1) {
            state := S.IDLE
          }
        }
      }

      is(S.READ) {
        outReq.valid := (rdInFlight < rdFifoDepth)
        outReq.write := False
        outReq.addr  := addrReg

        when(outReq.fire) {
          addrReg := addrReg + 1
          remReg  := remReg - 1
          when(remReg === 1) {
            state := S.IDLE
          }
        }
      }
    }
  } else if (userW < coreW) {
    // =========================================================================
    // Narrow user bus -> wide controller block (e.g. 64/32-bit -> 128-bit)
    // =========================================================================
    val beatsPerBlock = coreW / userW
    val phaseBits     = log2Up(beatsPerBlock)
    val beatBytes     = userW / 8

    case class RMeta() extends Bundle {
      val firstBeat = UInt(phaseBits bits)
      val lastBeat  = UInt(phaseBits bits)
    }
    val rMetaFifo = new DistLowLatencyFifo(RMeta(), rdFifoDepth)

    val blockAddrReg = Reg(UInt(config.addrWidth bits)) init(0)
    val remReg       = Reg(UInt(burstConfig.countBits bits)) init(0)
    val rwPhase      = Reg(UInt(phaseBits bits)) init(0)

    val wPackPending = RegInit(False)
    val wPackData    = Reg(Vec(Bits(userW bits), beatsPerBlock))
    val wPackStrb    = Reg(Vec(Bits(beatBytes bits), beatsPerBlock))
    wPackStrb.foreach(_.init(0))

    rMetaFifo.io.push.valid   := False
    rMetaFifo.io.push.payload.firstBeat := 0
    rMetaFifo.io.push.payload.lastBeat  := 0

    // Read response unpacker
    val rDrainActive = RegInit(False)
    val rCurPhase    = Reg(UInt(phaseBits bits)) init(0)
    val curRSlice    = rDrainActive ? rCurPhase | rMetaFifo.io.pop.payload.firstBeat
    val rSlices      = rPop.payload.subdivideIn(beatsPerBlock slices)

    io.bus.rdata.valid   := rPop.valid && rMetaFifo.io.pop.valid
    io.bus.rdata.payload := rSlices(curRSlice)
    rPop.ready             := False
    rMetaFifo.io.pop.ready := False

    when(io.bus.rdata.fire) {
      when(curRSlice === rMetaFifo.io.pop.payload.lastBeat) {
        rPop.ready             := True
        rMetaFifo.io.pop.ready := True
        rDrainActive           := False
      } otherwise {
        rCurPhase    := curRSlice + 1
        rDrainActive := True
      }
    }

    switch(state) {
      is(S.IDLE) {
        when(io.bus.cmd.fire && io.bus.cmd.count =/= 0) {
          blockAddrReg := (io.bus.cmd.addr >> phaseBits).resized
          rwPhase      := io.bus.cmd.addr(phaseBits - 1 downto 0)
          remReg       := io.bus.cmd.count
          wPackPending := False
          wPackStrb.foreach(_ := 0)
          state        := io.bus.cmd.write ? S.WRITE | S.READ
        }
      }

      is(S.WRITE) {
        when(!wPackPending) {
          io.bus.wdata.ready := True
          when(io.bus.wdata.fire) {
            wPackData(rwPhase) := io.bus.wdata.payload.data
            wPackStrb(rwPhase) := io.bus.wdata.payload.strb
            remReg := remReg - 1
            when(rwPhase === (beatsPerBlock - 1) || remReg === 1) {
              wPackPending := True
            } otherwise {
              rwPhase := rwPhase + 1
            }
          }
        } otherwise {
          outReq.valid := True
          outReq.write := True
          outReq.addr  := blockAddrReg
          outReq.wdata := wPackData.asBits
          outReq.wstrb := wPackStrb.asBits
          when(outReq.fire) {
            wPackPending := False
            wPackStrb.foreach(_ := 0)
            rwPhase      := 0
            blockAddrReg := blockAddrReg + 1
            when(remReg === 0) {
              state := S.IDLE
            }
          }
        }
      }

      is(S.READ) {
        val availInBlock  = (U(beatsPerBlock, phaseBits + 1 bits) - rwPhase.resize(phaseBits + 1))
        val takeFromBlock = (remReg < availInBlock.resized) ? remReg.resize(phaseBits + 1) | availInBlock
        val endPhase      = (rwPhase.resize(phaseBits + 1) + takeFromBlock - 1).resize(phaseBits)

        outReq.valid := (rdInFlight < rdFifoDepth) && rMetaFifo.io.push.ready
        outReq.write := False
        outReq.addr  := blockAddrReg

        when(outReq.fire) {
          rMetaFifo.io.push.valid             := True
          rMetaFifo.io.push.payload.firstBeat := rwPhase
          rMetaFifo.io.push.payload.lastBeat  := endPhase
          blockAddrReg := blockAddrReg + 1
          rwPhase      := 0
          remReg       := remReg - takeFromBlock.resized
          when(remReg === takeFromBlock.resized) {
            state := S.IDLE
          }
        }
      }
    }
  } else {
    // =========================================================================
    // Wide user bus -> narrower controller block (e.g. 256-bit -> 128-bit)
    // =========================================================================
    val blocksPerWord = userW / coreW
    val subBits       = log2Up(blocksPerWord)

    val blockAddrReg = Reg(UInt(config.addrWidth bits)) init(0)
    val remReg       = Reg(UInt(burstConfig.countBits bits)) init(0)
    val subIdx       = Reg(UInt(subBits bits)) init(0)

    val rWordBuf = Reg(Vec(Bits(coreW bits), blocksPerWord))
    val rSubIdx  = Reg(UInt(subBits bits)) init(0)

    val isLastRSub = (rSubIdx === (blocksPerWord - 1))
    io.bus.rdata.valid   := rPop.valid && isLastRSub
    rPop.ready           := !isLastRSub || io.bus.rdata.ready
    val assembledRWord   = Vec(Bits(coreW bits), blocksPerWord)
    for (i <- 0 until blocksPerWord) {
      assembledRWord(i) := (if (i == blocksPerWord - 1) rPop.payload else rWordBuf(i))
    }
    io.bus.rdata.payload := assembledRWord.asBits

    when(rPop.fire) {
      when(isLastRSub) {
        rSubIdx := 0
      } otherwise {
        rWordBuf(rSubIdx) := rPop.payload
        rSubIdx := rSubIdx + 1
      }
    }

    switch(state) {
      is(S.IDLE) {
        when(io.bus.cmd.fire && io.bus.cmd.count =/= 0) {
          blockAddrReg := (io.bus.cmd.addr << subBits).resized
          remReg       := io.bus.cmd.count
          subIdx       := 0
          state        := io.bus.cmd.write ? S.WRITE | S.READ
        }
      }

      is(S.WRITE) {
        val wSlices = io.bus.wdata.payload.data.subdivideIn(blocksPerWord slices)
        val sSlices = io.bus.wdata.payload.strb.subdivideIn(blocksPerWord slices)
        outReq.valid       := io.bus.wdata.valid
        outReq.write       := True
        outReq.addr        := blockAddrReg
        outReq.wdata       := wSlices(subIdx)
        outReq.wstrb       := sSlices(subIdx)
        io.bus.wdata.ready := outReq.ready && (subIdx === (blocksPerWord - 1))

        when(outReq.fire) {
          blockAddrReg := blockAddrReg + 1
          when(subIdx === (blocksPerWord - 1)) {
            subIdx := 0
            remReg := remReg - 1
            when(remReg === 1) {
              state := S.IDLE
            }
          } otherwise {
            subIdx := subIdx + 1
          }
        }
      }

      is(S.READ) {
        outReq.valid := (rdInFlight < rdFifoDepth)
        outReq.write := False
        outReq.addr  := blockAddrReg

        when(outReq.fire) {
          blockAddrReg := blockAddrReg + 1
          when(subIdx === (blocksPerWord - 1)) {
            subIdx := 0
            remReg := remReg - 1
            when(remReg === 1) {
              state := S.IDLE
            }
          } otherwise {
            subIdx := subIdx + 1
          }
        }
      }
    }
  }
}
