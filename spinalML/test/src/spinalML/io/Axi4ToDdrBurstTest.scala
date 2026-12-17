// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.bus.amba4.axi._

import scala.collection.mutable
import scala.util.Random

/**
 * Generic unit tests for the `Axi4ToDdrBurst` <-> `Ddr3BurstBridge` adapter stack:
 * - byte-level `wstrb` preservation across native (128-bit), narrow (64-bit), and wide (256-bit) AXI widths
 * - multi-beat `AW`+`W`->`B` serialization and `AR`->`R` (`r.id`, `r.last`, `r.resp`)
 * - `rMetaFifo` saturation and randomized downstream/upstream backpressure (`req.ready`, `axi.r.ready`)
 */
class Axi4ToDdrBurstTest extends AnyFunSuite {

  private class AxiToBurstBridgeHarness(
    val axiWidth: Int,
    val rMetaDepth: Int = 4,
    val rdFifoDepth: Int = 16
  ) extends Component {
    val axiCfg   = Axi4Config(addressWidth = 32, dataWidth = axiWidth, idWidth = 4)
    val ddrCfg   = ddr3.Ddr3Config.simulation()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = axiWidth)

    val io = new Bundle {
      val axi = slave(Axi4(axiCfg))
      val req = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp = slave Flow(ddr3.Ddr3Rsp(ddrCfg.wordBits))
    }

    val axiToBurst = new ddr3.Axi4ToDdrBurst(axiCfg, burstCfg, rMetaDepth = rMetaDepth)
    val bridge     = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg, rdFifoDepth = rdFifoDepth)

    axiToBurst.io.axi  <> io.axi
    axiToBurst.io.burst <> bridge.io.bus
    bridge.io.init_done := True
    io.req              <> bridge.io.req
    bridge.io.rsp       <> io.rsp
  }

  private def runBridgeVerification(axiWidth: Int, useRandomBackpressure: Boolean): Unit = {
    val rMetaDepth = 4
    val bytePerAxi = axiWidth / 8
    val wordShift  = Integer.numberOfTrailingZeros(bytePerAxi)

    SimConfig.withVerilator.compile(new AxiToBurstBridgeHarness(axiWidth = axiWidth, rMetaDepth = rMetaDepth)).doSim { dut =>
      dut.clockDomain.forkStimulus(period = 10)

      dut.io.axi.aw.valid #= false
      dut.io.axi.aw.addr  #= 0
      dut.io.axi.aw.id    #= 0
      dut.io.axi.aw.len   #= 0
      dut.io.axi.aw.size  #= wordShift
      dut.io.axi.aw.burst #= 1
      dut.io.axi.aw.lock  #= 0
      dut.io.axi.aw.cache #= 0
      dut.io.axi.aw.prot  #= 0
      dut.io.axi.aw.qos   #= 0

      dut.io.axi.w.valid #= false
      dut.io.axi.w.data  #= 0
      dut.io.axi.w.strb  #= 0
      dut.io.axi.w.last  #= false

      dut.io.axi.b.ready #= true

      dut.io.axi.ar.valid #= false
      dut.io.axi.ar.addr  #= 0
      dut.io.axi.ar.id    #= 0
      dut.io.axi.ar.len   #= 0
      dut.io.axi.ar.size  #= wordShift
      dut.io.axi.ar.burst #= 1
      dut.io.axi.ar.lock  #= 0
      dut.io.axi.ar.cache #= 0
      dut.io.axi.ar.prot  #= 0
      dut.io.axi.ar.qos   #= 0

      dut.io.axi.r.ready #= true

      dut.io.req.ready         #= true
      dut.io.rsp.valid         #= false
      dut.io.rsp.payload.rdata #= 0

      dut.clockDomain.waitSampling(5)

      val rng = new Random(0x5A170000L + axiWidth)

      // Behavioral 128-bit backing memory (core block = 16 bytes) + variable read latency
      val ddrMem   = mutable.Map[BigInt, BigInt]()
      val pendingR = mutable.Queue[(Int, BigInt)]()
      var simTick  = 0

      fork {
        while (true) {
          dut.clockDomain.waitSampling()
          simTick += 1

          dut.io.req.ready #= (!useRandomBackpressure || (rng.nextInt(3) != 0))
          dut.io.rsp.valid #= false

          if (dut.io.req.valid.toBoolean && dut.io.req.ready.toBoolean) {
            val blkAddr = dut.io.req.payload.addr.toBigInt
            if (dut.io.req.payload.write.toBoolean) {
              val wdata = dut.io.req.payload.wdata.toBigInt
              val wstrb = dut.io.req.payload.wstrb.toInt
              val old   = ddrMem.getOrElse(blkAddr, BigInt(0))
              var nw    = old
              for (b <- 0 until 16) {
                if (((wstrb >> b) & 1) != 0) {
                  val mask = BigInt(0xFF) << (8 * b)
                  nw = (nw & ~mask) | (wdata & mask)
                }
              }
              ddrMem(blkAddr) = nw
            } else {
              val delay = if (useRandomBackpressure) 1 + rng.nextInt(4) else 1
              pendingR.enqueue((simTick + delay, ddrMem.getOrElse(blkAddr, BigInt(0))))
            }
          }

          if (pendingR.nonEmpty && pendingR.front._1 <= simTick) {
            val (_, data) = pendingR.dequeue()
            dut.io.rsp.valid         #= true
            dut.io.rsp.payload.rdata #= data
          }
        }
      }

      // Golden byte-addressed reference memory
      val refMem = mutable.Map[Long, Byte]()
      def refWrite(byteAddr: Long, data: BigInt, strb: BigInt): Unit = {
        for (b <- 0 until bytePerAxi) {
          if (strb.testBit(b)) {
            refMem(byteAddr + b) = ((data >> (8 * b)) & 0xFF).toByte
          }
        }
      }
      def refRead(byteAddr: Long): BigInt = {
        var acc = BigInt(0)
        for (b <- 0 until bytePerAxi) {
          val v = refMem.getOrElse(byteAddr + b, 0.toByte).toInt & 0xFF
          acc |= (BigInt(v) << (8 * b))
        }
        acc
      }

      def writeBurst(byteAddr: Long, id: Int, beats: Seq[(BigInt, BigInt)]): Unit = {
        require(beats.nonEmpty)
        dut.io.axi.aw.valid #= true
        dut.io.axi.aw.addr  #= byteAddr
        dut.io.axi.aw.id    #= id
        dut.io.axi.aw.len   #= (beats.length - 1)

        var awDone = false
        var cyc    = 0
        while (!awDone && cyc < 5000) {
          dut.clockDomain.waitSampling()
          awDone = dut.io.axi.aw.ready.toBoolean
          cyc += 1
        }
        dut.io.axi.aw.valid #= false
        assert(awDone, s"AW timeout at 0x${byteAddr.toHexString} (width=$axiWidth)")

        for ((beatData, beatIdx) <- beats.zipWithIndex) {
          val (data, strb) = beatData
          dut.io.axi.w.valid #= true
          dut.io.axi.w.data  #= data
          dut.io.axi.w.strb  #= strb
          dut.io.axi.w.last  #= (beatIdx == beats.length - 1)

          var wDone = false
          cyc = 0
          while (!wDone && cyc < 5000) {
            dut.clockDomain.waitSampling()
            wDone = dut.io.axi.w.ready.toBoolean
            cyc += 1
          }
          assert(wDone, s"W timeout at beat $beatIdx (width=$axiWidth)")
          refWrite(byteAddr + beatIdx.toLong * bytePerAxi, data, strb)
        }
        dut.io.axi.w.valid #= false
        dut.io.axi.w.last  #= false

        var bDone = false
        cyc = 0
        while (!bDone && cyc < 5000) {
          dut.clockDomain.waitSampling()
          if (dut.io.axi.b.valid.toBoolean && dut.io.axi.b.ready.toBoolean) {
            assert(dut.io.axi.b.id.toInt == id, s"B.id mismatch: got ${dut.io.axi.b.id.toInt} expected $id")
            assert(dut.io.axi.b.resp.toInt == 0, s"B.resp non-zero: ${dut.io.axi.b.resp.toInt}")
            bDone = true
          }
          cyc += 1
        }
        assert(bDone, s"B timeout (width=$axiWidth)")
      }

      def issueAr(byteAddr: Long, id: Int, lenM1: Int): Unit = {
        dut.io.axi.ar.valid #= true
        dut.io.axi.ar.addr  #= byteAddr
        dut.io.axi.ar.id    #= id
        dut.io.axi.ar.len   #= lenM1
        var arDone = false
        var cyc    = 0
        while (!arDone && cyc < 10000) {
          dut.clockDomain.waitSampling()
          arDone = dut.io.axi.ar.ready.toBoolean
          cyc += 1
        }
        dut.io.axi.ar.valid #= false
        assert(arDone, s"AR timeout at 0x${byteAddr.toHexString} (width=$axiWidth)")
      }

      def collectReads(expectedReads: Seq[(Long, Int, Int)]): Unit = {
        for ((baseAddr, expId, nBeats) <- expectedReads) {
          for (beat <- 0 until nBeats) {
            var gotBeat = false
            var cyc     = 0
            while (!gotBeat && cyc < 10000) {
              if (useRandomBackpressure) {
                dut.io.axi.r.ready #= (rng.nextInt(4) != 0)
              } else {
                dut.io.axi.r.ready #= true
              }
              dut.clockDomain.waitSampling()
              if (dut.io.axi.r.valid.toBoolean && dut.io.axi.r.ready.toBoolean) {
                val gotData = dut.io.axi.r.data.toBigInt
                val gotId   = dut.io.axi.r.id.toInt
                val gotLast = dut.io.axi.r.last.toBoolean
                val gotResp = dut.io.axi.r.resp.toInt
                val expData = refRead(baseAddr + beat.toLong * bytePerAxi)
                assert(gotId == expId, s"R.id mismatch at 0x${baseAddr.toHexString}: got $gotId expected $expId")
                assert(gotLast == (beat == nBeats - 1), s"R.last mismatch at beat $beat/$nBeats: got $gotLast")
                assert(gotResp == 0, s"R.resp non-zero: $gotResp")
                assert(gotData == expData, f"R.data mismatch at 0x${baseAddr + beat * bytePerAxi}%x: got=0x$gotData%x exp=0x$expData%x")
                gotBeat = true
              }
              cyc += 1
            }
            assert(gotBeat, s"R timeout at 0x${baseAddr.toHexString} beat $beat/$nBeats (width=$axiWidth)")
          }
        }
        dut.io.axi.r.ready #= true
      }

      def randWord(): BigInt = {
        var acc = BigInt(0)
        for (b <- 0 until bytePerAxi) {
          acc |= (BigInt(rng.nextInt(256)) << (8 * b))
        }
        acc
      }
      val fullStrb = (BigInt(1) << bytePerAxi) - 1

      // 1. Seed initial full-strobe bursts at word-aligned and unaligned DDR block boundaries
      val base0 = 0x100L
      val base1 = base0 + bytePerAxi.toLong // exercises unaligned 64->128 phase=1 when axiWidth=64
      writeBurst(base0, id = 2, (0 until 4).map(_ => (randWord(), fullStrb)))
      writeBurst(base1 + 4L * bytePerAxi, id = 5, (0 until 3).map(_ => (randWord(), fullStrb)))

      // 2. Partial byte-enable overwrites (edge bytes, alternating nibbles, zero strobe)
      val partialMasks = Seq(
        BigInt(1),
        BigInt(1) << (bytePerAxi - 1),
        BigInt("0F" * (bytePerAxi / 8), 16) | (BigInt(0xA5) & fullStrb),
        BigInt(0)
      )
      for ((mask, idx) <- partialMasks.zipWithIndex) {
        val masked = mask & fullStrb
        val addr   = base0 + idx.toLong * bytePerAxi
        writeBurst(addr, id = (idx + 3) & 0xF, Seq((randWord(), masked)))
      }

      // 3. Multi-beat partial-strobe write burst
      writeBurst(
        base1,
        id = 9,
        Seq(
          (randWord(), (BigInt(0x55) | (BigInt(0x12) << (bytePerAxi / 2))) & fullStrb),
          (randWord(), fullStrb),
          (randWord(), BigInt(1) << (bytePerAxi - 1))
        )
      )

      // 4. Verify readback across different burst lengths and IDs
      val verifyReqs = Seq(
        (base0, 1, 4),
        (base1, 4, 3),
        (base1 + 4L * bytePerAxi, 7, 3)
      )
      for ((addr, id, nBeats) <- verifyReqs) {
        issueAr(addr, id, nBeats - 1)
        collectReads(Seq((addr, id, nBeats)))
      }

      // 5. Saturate rMetaFifo (depth=4) with axi.r.ready stalled, verify backpressure + full drain
      dut.io.axi.r.ready #= false
      val queuedReads = (0 until (rMetaDepth + 3)).map { i =>
        val addr   = if ((i & 1) == 0) base0 else base1
        val nBeats = (i % 3) + 1
        (addr, (i + 2) & 0xF, nBeats)
      }
      val drainDone = fork {
        // Hold R stalled briefly so rMetaFifo fills past capacity and exerts AR backpressure
        dut.clockDomain.waitSampling(30)
        collectReads(queuedReads)
      }
      for ((addr, id, nBeats) <- queuedReads) {
        issueAr(addr, id, nBeats - 1)
      }
      drainDone.join()

      // 6. Verify subsequent AW+W->B still succeeds after queue drain
      val postAddr = 0x400L
      writeBurst(postAddr, id = 11, Seq((randWord(), fullStrb), (randWord(), BigInt(0x0F))))
      issueAr(postAddr, id = 12, lenM1 = 1)
      collectReads(Seq((postAddr, 12, 2)))
    }
  }

  test("Axi4ToDdrBurst + Ddr3BurstBridge 128-bit native: partial wstrb and rMetaFifo backpressure") {
    runBridgeVerification(axiWidth = 128, useRandomBackpressure = true)
  }

  test("Axi4ToDdrBurst + Ddr3BurstBridge 64-bit narrow-to-128: unaligned phase, partial wstrb, and stalls") {
    runBridgeVerification(axiWidth = 64, useRandomBackpressure = true)
  }

  test("Axi4ToDdrBurst + Ddr3BurstBridge 256-bit wide-to-128: burst splitting and partial wstrb") {
    runBridgeVerification(axiWidth = 256, useRandomBackpressure = false)
  }
}
