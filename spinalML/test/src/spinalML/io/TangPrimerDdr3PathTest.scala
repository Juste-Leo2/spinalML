// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinal.lib.bus.amba4.axilite.AxiLite4
import spinalML.dtypes.{I4, I8}
import spinalML.engine.{EngineConfig, FoldedLayerParams, FoldedPlanner}
import spinalML.examples.Mnistw4a8Weights
import spinalML.memory.{DdrAdapter, FenceConfig}
import spinalML.nn._

import scala.collection.mutable
import scala.util.Random

/**
 * Targeted Verilator integration tests for the synchronous 75.94 MHz 128-bit
 * Tang Primer 20K DDR3 datapath (`useAsyncAxiClock = false`):
 *
 * 1. `Accelerator(GemmFolded)` + `DdrAdapter` + `Axi4ToDdrBurst` + `Ddr3BurstBridge(rdFifoDepth = 32)`
 *    on a single clock domain with realistic `Ddr3ControllerCore`-like burst latency, row-miss/refresh
 *    stalls, and host 1-beat `'W'` writes on MNIST W4A8 (`Model.spec` + `tang20kCompact`).
 * 2. Full `UartSoC(externalDram = true)` + `Axi4ToDdrBurst` + `Ddr3BurstBridge(rdFifoDepth = 32)` E2E
 *    over UART (`'V'`, `'W'`, `'D'`, `'C'`, `'R'`) on the exact single-clock `75.94 MHz` topology.
 */
class TangPrimerDdr3PathTest extends AnyFunSuite {

  private def refRneShift(x: Long, shift: Int): Long = {
    if (shift <= 0) return x
    if (shift >= 64) return 0L
    val floorDiv = x >> shift
    val rem = x - (floorDiv << shift)
    val half = 1L << (shift - 1)
    if (rem > half) floorDiv + 1
    else if (rem == half && (floorDiv & 1L) != 0L) floorDiv + 1
    else floorDiv
  }

  private def clampI8(x: Long): Int =
    scala.math.max(-128L, scala.math.min(127L, x)).toInt

  private def signExtend4(v: Int): Int = {
    val n = v & 0xF
    if ((n & 0x8) != 0) n - 16 else n
  }

  private def buildMnistCase(axiCfg: Axi4Config, engCfg: EngineConfig) = {
    val rng = new Random(0x5045)
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(1, 2, kernelSize = 5, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2),
      Flatten(),
      Linear(288, 10, customWeightType = Some(I4()))
    )
    val convW = Mnistw4a8Weights.convWq.flatten
    val convB = Mnistw4a8Weights.convBq
    val fcW   = Seq.fill(10 * 288)(signExtend4(rng.nextInt(16)))
    val fcB   = Seq.fill(10)(rng.nextInt(41) - 20)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = convW, biasesInt = convB, scaleMuls = Seq(160, 180), shift = 9, isW4 = true),
      4 -> FoldedLayerParams(weightsInt = fcW,   biasesInt = fcB,   scaleMuls = Seq.fill(10)(140), shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(28, 28, 1), spec, paramsMap, engCfg, axiCfg.dataWidth)
    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    (spec, paramsMap, blob, convW, convB, fcW, fcB)
  }

  private def mnistGolden(
    img: Array[Array[Int]],
    convW: Seq[Int],
    convB: Seq[Int],
    fcW: Seq[Int],
    fcB: Seq[Int],
    shift0: Int = 9,
    shift1: Int = 10
  ): Seq[Int] = {
    val convOut = Array.ofDim[Int](24, 24, 2)
    val mulsC = Seq(160L, 180L)
    for (yo <- 0 until 24; xo <- 0 until 24; oc <- 0 until 2) {
      var acc = 0L
      for (ky <- 0 until 5; kx <- 0 until 5) {
        acc += img(yo + ky)(xo + kx).toLong * convW(oc * 25 + ky * 5 + kx).toLong
      }
      var q = refRneShift((acc + convB(oc)) * mulsC(oc), shift0)
      if (q < 0) q = 0
      convOut(yo)(xo)(oc) = clampI8(q)
    }
    val poolOut = Array.ofDim[Int](12, 12, 2)
    for (yo <- 0 until 12; xo <- 0 until 12; c <- 0 until 2) {
      poolOut(yo)(xo)(c) = Seq(
        convOut(yo * 2)(xo * 2)(c),
        convOut(yo * 2)(xo * 2 + 1)(c),
        convOut(yo * 2 + 1)(xo * 2)(c),
        convOut(yo * 2 + 1)(xo * 2 + 1)(c)
      ).max
    }
    val flat = for (y <- 0 until 12; x <- 0 until 12; c <- 0 until 2) yield poolOut(y)(x)(c)
    for (oc <- 0 until 10) yield {
      var acc = 0L
      for (k <- 0 until 288) acc += flat(k).toLong * fcW(oc * 288 + k).toLong
      clampI8(refRneShift((acc + fcB(oc)) * 140L, shift1))
    }
  }

  /**
   * Simulates Ddr3ControllerCore-style 128-bit block memory:
   * - optional refresh/row-miss pauses on `req.ready`
   * - multi-cycle initial read latency (~10 cycles) followed by streaming `rsp.valid` beats
   *   so `rdFifoDepth = 32` is actively exercised across >32-beat bursts (like 49-beat IMG).
   */
  private def spawnDdr3BehavioralSlave(
    cd: ClockDomain,
    req: Stream[ddr3.Ddr3Req],
    rsp: Flow[ddr3.Ddr3Rsp],
    mem: mutable.Map[BigInt, BigInt],
    realisticStalls: Boolean,
    seed: Long
  ): Unit = {
    val rng = new Random(seed)
    val rspPipe = mutable.Queue[(Long, BigInt)]()
    var simTick = 0L
    var stallLeft = 0
    var lastRowKey = -1L
    var prevWasRd = false

    fork {
      while (true) {
        cd.waitSampling()
        simTick += 1

        // Sample signals from the just-completed posedge BEFORE driving next-cycle inputs
        val reqValid = req.valid.toBoolean
        val reqReady = req.ready.toBoolean
        val blkAddr  = req.payload.addr.toBigInt
        val isWrite  = req.payload.write.toBoolean
        val wdata    = req.payload.wdata.toBigInt
        val wstrb    = req.payload.wstrb.toInt

        rsp.valid #= false

        if (reqValid && reqReady) {
          val rowKey = (blkAddr >> 7).toLong // colWidth=10 -> 128 BL8 blocks per row
          val rowSwitchPenalty = if (realisticStalls && (rowKey != lastRowKey || prevWasRd == isWrite)) 4 else 0
          lastRowKey = rowKey
          prevWasRd = !isWrite

          if (isWrite) {
            val old = mem.getOrElse(blkAddr, BigInt(0))
            var nw  = old
            for (b <- 0 until 16) {
              if (((wstrb >> b) & 1) != 0) {
                val mask = BigInt(0xFF) << (8 * b)
                nw = (nw & ~mask) | (wdata & mask)
              }
            }
            mem(blkAddr) = nw
            if (rowSwitchPenalty > 0) stallLeft = scala.math.max(stallLeft, rowSwitchPenalty)
          } else {
            val baseLat = if (realisticStalls) 9 + rowSwitchPenalty + rng.nextInt(3) else 9
            val readyAt = scala.math.max(simTick + baseLat, rspPipe.lastOption.map(_._1 + 1).getOrElse(0L))
            rspPipe.enqueue((readyAt, mem.getOrElse(blkAddr, BigInt(0))))
          }
        }

        if (stallLeft > 0) {
          stallLeft -= 1
        } else if (realisticStalls && (simTick % 592 == 0)) {
          // Periodic 7.8 us @ 75.94 MHz refresh stall
          stallLeft = 18
        } else if (realisticStalls && rng.nextInt(19) == 0) {
          stallLeft = 1 + rng.nextInt(3)
        }
        req.ready #= (stallLeft == 0)

        if (rspPipe.nonEmpty && rspPipe.front._1 <= simTick) {
          val (_, rdata) = rspPipe.dequeue()
          rsp.valid         #= true
          rsp.payload.rdata #= rdata
        }
      }
    }
  }

  private class SyncDdr3AcceleratorHarness extends Component {
    val axiCfg   = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg   = ddr3.Ddr3Config.tangPrimer20k()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = 128)
    val engCfg   = EngineConfig.GemmFolded.tang20kCompact
    val (spec, _, _, _, _, _, _) = buildMnistCase(axiCfg, engCfg)

    val io = new Bundle {
      val ctrlBus    = slave(AxiLite4(addressWidth = 8, dataWidth = 32))
      val wrEnable   = in Bool()
      val wrAddr     = in UInt(32 bits)
      val wrData     = in Bits(128 bits)
      val wrStrb     = in Bits(16 bits)
      val wrReady    = out Bool()
      val outValid   = out Bool()
      val outByte    = out Bits(8 bits)
      val outReady   = in Bool()
      val accBusy    = out Bool()
      val accDone    = out Bool()
      val req        = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp        = slave Flow(ddr3.Ddr3Rsp(ddrCfg.wordBits))
    }

    val acc = new Accelerator(
      dataType     = I8(),
      inputShape   = Seq(28, 28, 1),
      modelSpec    = spec,
      axiConfig    = axiCfg,
      engineConfig = engCfg
    )
    val adapter = new DdrAdapter(
      axiConfig  = axiCfg,
      imgBase    = 0x10000,
      weightBase = 0x20000,
      fence      = FenceConfig.strictDram
    )
    val axiToBurst = new ddr3.Axi4ToDdrBurst(axiCfg, burstCfg)
    val bridge     = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg, rdFifoDepth = 32)

    acc.io.ctrlBus     <> io.ctrlBus
    adapter.io.axi     <> acc.io.axiMaster
    adapter.io.wrEnable := io.wrEnable
    adapter.io.wrAddr   := io.wrAddr
    adapter.io.wrData   := io.wrData
    adapter.io.wrStrb   := io.wrStrb
    io.wrReady          := adapter.io.wrReady

    axiToBurst.io.axi  <> adapter.extIo.ddrMaster
    axiToBurst.io.burst <> bridge.io.bus
    bridge.io.init_done := True
    io.req             <> bridge.io.req
    bridge.io.rsp      <> io.rsp

    io.outValid := acc.io.outStream.stream.valid
    io.outByte  := acc.io.outStream.stream.payload(0).asBits.resize(8)
    acc.io.outStream.stream.ready := io.outReady
    io.accBusy  := acc.io.busy
    io.accDone  := acc.io.done
  }

  test("TangPrimer20k sync 128-bit DdrAdapter + Axi4ToDdrBurst + Ddr3BurstBridge(32) MNIST W4A8") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val (_, _, blob, convW, convB, fcW, fcB) = buildMnistCase(axiCfg, engCfg)

    val rng = new Random(0xC0DE)
    val img = Array.fill(28, 28)(rng.nextInt(121) - 60)
    val imgBytes = (for (y <- 0 until 28; x <- 0 until 28) yield (img(y)(x) & 0xFF).toByte).toArray
    val expected = mnistGolden(img, convW, convB, fcW, fcB)

    SimConfig.withVerilator.compile(new SyncDdr3AcceleratorHarness).doSim { dut =>
      dut.clockDomain.forkStimulus(period = 13168) // 75.94 MHz (ps)
      dut.io.wrEnable  #= false
      dut.io.wrAddr    #= 0
      dut.io.wrData    #= 0
      dut.io.wrStrb    #= 0
      dut.io.outReady  #= true
      dut.io.req.ready #= true
      dut.io.rsp.valid #= false
      dut.io.rsp.payload.rdata #= 0

      dut.io.ctrlBus.aw.valid #= false
      dut.io.ctrlBus.aw.addr  #= 0
      dut.io.ctrlBus.w.valid  #= false
      dut.io.ctrlBus.w.data   #= 0
      dut.io.ctrlBus.w.strb   #= 0xF
      dut.io.ctrlBus.b.ready  #= true
      dut.io.ctrlBus.ar.valid #= false
      dut.io.ctrlBus.ar.addr  #= 0
      dut.io.ctrlBus.r.ready  #= true

      dut.clockDomain.waitSampling(10)

      val ddrMem = mutable.Map[BigInt, BigInt]()
      spawnDdr3BehavioralSlave(dut.clockDomain, dut.io.req, dut.io.rsp, ddrMem, realisticStalls = true, seed = 0x1234L)

      def hostWriteBytes(baseAddr: Int, data: Array[Byte]): Unit = {
        val paddedLen = ((data.length + 15) / 16) * 16
        for (off <- 0 until paddedLen by 16) {
          var word = BigInt(0)
          for (b <- 0 until 16) {
            val v = if (off + b < data.length) (data(off + b) & 0xFF) else 0
            word |= (BigInt(v) << (8 * b))
          }
          dut.io.wrEnable #= true
          dut.io.wrAddr   #= (baseAddr + off)
          dut.io.wrData   #= word
          dut.io.wrStrb   #= 0xFFFF
          var accepted = false
          while (!accepted) {
            dut.clockDomain.waitSampling()
            accepted = dut.io.wrReady.toBoolean
          }
          dut.io.wrEnable #= false
        }
      }

      def writeCsr(addr: Int, value: Int): Unit = {
        dut.io.ctrlBus.aw.valid #= true
        dut.io.ctrlBus.aw.addr  #= addr
        dut.io.ctrlBus.w.valid  #= true
        dut.io.ctrlBus.w.data   #= value & 0xFFFFFFFFL
        dut.io.ctrlBus.w.strb   #= 0xF
        var awDone = false
        var wDone  = false
        while (!awDone || !wDone) {
          dut.clockDomain.waitSampling()
          if (!awDone && dut.io.ctrlBus.aw.ready.toBoolean) {
            awDone = true
            dut.io.ctrlBus.aw.valid #= false
          }
          if (!wDone && dut.io.ctrlBus.w.ready.toBoolean) {
            wDone = true
            dut.io.ctrlBus.w.valid #= false
          }
        }
        while (!dut.io.ctrlBus.b.valid.toBoolean) dut.clockDomain.waitSampling()
        dut.clockDomain.waitSampling()
      }

      hostWriteBytes(0x10000, imgBytes)
      hostWriteBytes(0x20000, blob)
      dut.clockDomain.waitSampling(100)

      // Verify backing ddrMem matches uploaded image and weights before starting accelerator
      def checkDdrBytes(baseAddr: Int, data: Array[Byte], label: String): Unit = {
        val paddedLen = ((data.length + 15) / 16) * 16
        var bad = 0
        for (off <- 0 until paddedLen by 16) {
          val blk = BigInt((baseAddr + off) >>> 4)
          val got = ddrMem.getOrElse(blk, BigInt(0))
          var exp = BigInt(0)
          for (b <- 0 until 16) {
            val v = if (off + b < data.length) (data(off + b) & 0xFF) else 0
            exp |= (BigInt(v) << (8 * b))
          }
          if (got != exp) {
            if (bad < 5) println(f"[SyncDDR3Path] $label mismatch at blk=0x$blk%x (+0x$off%x): exp=0x$exp%032x got=0x$got%032x")
            bad += 1
          }
        }
        println(s"[SyncDDR3Path] $label backing check: ${paddedLen / 16} beats, mismatches=$bad")
        assert(bad == 0, s"$label backing memory corrupted before accelerator start ($bad mismatches)")
      }
      checkDdrBytes(0x10000, imgBytes, "IMG")
      checkDdrBytes(0x20000, blob, "WEIGHTS")

      writeCsr(0x08, 0x10000)
      writeCsr(0x0C, 0x20000)
      writeCsr(0x00, 0x01)

      val got = mutable.ArrayBuffer[Int]()
      var cyc = 0
      while (got.length < 10 && cyc < 100000) {
        dut.clockDomain.waitSampling()
        cyc += 1
        if (dut.io.outValid.toBoolean && dut.io.outReady.toBoolean) {
          val raw = dut.io.outByte.toInt & 0xFF
          got += (if (raw >= 128) raw - 256 else raw)
        }
      }

      println(s"[SyncDDR3Path] cycles=$cyc got=${got.toSeq} expected=$expected")
      assert(got.length == 10, s"Expected 10 logits within 100k cycles, got ${got.length}")
      assert(got.toSeq == expected, s"Sync DDR3 path mismatch: got=${got.toSeq} expected=$expected")
    }
  }

  test("TangPrimer20k sync 75.94 MHz UartSoC(externalDram=true) + Axi4ToDdrBurst + Ddr3BurstBridge(32) MNIST E2E") {
    val axiCfg   = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg   = ddr3.Ddr3Config.tangPrimer20k()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = 128)
    val engCfg   = EngineConfig.GemmFolded.tang20kCompact
    val (spec, _, blob, convW, convB, fcW, fcB) = buildMnistCase(axiCfg, engCfg)

    val rng = new Random(0xC0DE)
    val img = Array.fill(28, 28)(rng.nextInt(121) - 60)
    val imgBytes = (for (y <- 0 until 28; x <- 0 until 28) yield (img(y)(x) & 0xFF).toByte).toArray
    val expected = mnistGolden(img, convW, convB, fcW, fcB)

    val syncFreqHz = 75937500L
    val simBaud    = syncFreqHz / 16L // 16 cycles/bit for fast UART E2E simulation

    class SyncUartDdr3Top extends Component {
      val resetN = in Bool()
      val uartRx = in Bool()
      val uartTx = out Bool()
      val req    = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp    = slave Flow(ddr3.Ddr3Rsp(ddrCfg.wordBits))

      val soc = new UartSoC(
        acceleratorFactory = () => new Accelerator(I8(), Seq(28, 28, 1), spec, axiConfig = axiCfg, engineConfig = engCfg),
        clkFreq            = BigInt(syncFreqHz),
        baudRate           = BigInt(simBaud),
        axiConfig          = axiCfg,
        memoryWords        = 0,
        externalDram       = true
      )
      soc.io.resetN := resetN
      soc.io.uartRx := uartRx
      uartTx        := soc.io.uartTx
      val axiToBurst = new ddr3.Axi4ToDdrBurst(axiCfg, burstCfg)
      val bridge     = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg, rdFifoDepth = 32)
      axiToBurst.io.axi   <> soc.io.ddrMaster
      axiToBurst.io.burst <> bridge.io.bus
      bridge.io.init_done := True
      req                 <> bridge.io.req
      bridge.io.rsp       <> rsp
    }

    SimConfig.withVerilator.compile(new SyncUartDdr3Top).doSim { dut =>
      dut.clockDomain.forkStimulus(13168)
      dut.resetN #= false
      dut.uartRx #= true
      dut.req.ready #= true
      dut.rsp.valid #= false
      dut.rsp.payload.rdata #= 0
      dut.clockDomain.waitSampling(10)
      dut.resetN #= true
      dut.clockDomain.waitSampling(300) // BOOT POR (255 cycles)

      val ddrMem = mutable.Map[BigInt, BigInt]()
      spawnDdr3BehavioralSlave(dut.clockDomain, dut.req, dut.rsp, ddrMem, realisticStalls = true, seed = 0x5678L)

      val cyclesPerBit = 16
      def sendByte(b: Int): Unit = {
        dut.uartRx #= false
        dut.clockDomain.waitSampling(cyclesPerBit)
        for (i <- 0 until 8) {
          dut.uartRx #= (((b >> i) & 1) != 0)
          dut.clockDomain.waitSampling(cyclesPerBit)
        }
        dut.uartRx #= true
        dut.clockDomain.waitSampling(cyclesPerBit)
      }
      def recvByte(): Int = {
        var waitCycles = 0
        while (dut.uartTx.toBoolean && waitCycles < cyclesPerBit * 5000) {
          dut.clockDomain.waitSampling()
          waitCycles += 1
        }
        assert(!dut.uartTx.toBoolean, "UART TX start bit timeout")
        dut.clockDomain.waitSampling(cyclesPerBit + cyclesPerBit / 2)
        var v = 0
        for (i <- 0 until 8) {
          if (dut.uartTx.toBoolean) v |= (1 << i)
          dut.clockDomain.waitSampling(cyclesPerBit)
        }
        v
      }
      def writeCmd(addr: Int, data: Array[Byte]): Unit = {
        val padded = if (data.length % 16 == 0) data else data ++ Array.fill(16 - (data.length % 16))(0.toByte)
        sendByte(0x57) // 'W'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((padded.length >> (8 * b)) & 0xFF)
        for (byte <- padded) sendByte(byte & 0xFF)
        dut.clockDomain.waitSampling(100)
      }
      def csrCmd(addr: Int, value: Int): Unit = {
        sendByte(0x43) // 'C'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((value >> (8 * b)) & 0xFF)
        dut.clockDomain.waitSampling(40)
      }

      sendByte(0x56) // 'V'
      assert(recvByte() == 1, "Expected protocol version 1")

      writeCmd(0x10000, imgBytes)
      writeCmd(0x20000, blob)

      // Check 1-beat 'D' readback on first image and weight beats
      def dumpWord(addr: Int): Array[Byte] = {
        sendByte(0x44)
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        (0 until 16).map(_ => recvByte().toByte).toArray
      }
      assert(dumpWord(0x10000).sameElements(imgBytes.take(16)), "DDR3 'D' readback mismatch at 0x10000")
      assert(dumpWord(0x20000).sameElements(blob.take(16)), "DDR3 'D' readback mismatch at 0x20000")

      csrCmd(0x08, 0x10000)
      csrCmd(0x0C, 0x20000)
      csrCmd(0x00, 0x01)
      dut.clockDomain.waitSampling(60000)

      sendByte(0x52) // 'R'
      val got = (0 until 10).map { _ =>
        val raw = recvByte()
        if (raw >= 128) raw - 256 else raw
      }
      println(s"[SyncUartDdr3E2E] got=$got expected=$expected")
      assert(got == expected, s"Sync UartSoC DDR3 E2E mismatch: got=$got expected=$expected")
    }
  }

  test("TangPrimer20k async 54.00 MHz UartSoC + StreamFifoCC + 75.94 MHz Ddr3BurstBridge(32) MNIST E2E") {
    val axiCfg   = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg   = ddr3.Ddr3Config.tangPrimer20k()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = 128)
    val engCfg   = EngineConfig.GemmFolded.tang20kCompact
    val (spec, _, blob, convW, convB, fcW, fcB) = buildMnistCase(axiCfg, engCfg)

    val rng = new Random(0xC0DE)
    val img = Array.fill(28, 28)(rng.nextInt(121) - 60)
    val imgBytes = (for (y <- 0 until 28; x <- 0 until 28) yield (img(y)(x) & 0xFF).toByte).toArray
    val expected = mnistGolden(img, convW, convB, fcW, fcB)

    val hostFreqHz = 54000000L
    val simBaud    = hostFreqHz / 16L // 16 cycles/bit for fast UART E2E simulation

    class Async67UartDdr3Top extends Component {
      val hostClk = in Bool()
      val ddrClk  = in Bool()
      val resetN  = in Bool()
      val uartRx  = in Bool()
      val uartTx  = out Bool()
      val req     = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp     = slave Flow(ddr3.Ddr3Rsp(ddrCfg.wordBits))

      val hostCd = ClockDomain(hostClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))
      val coreCd = ClockDomain(ddrClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))

      val bridge = coreCd {
        val b = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg, rdFifoDepth = 32)
        b.io.init_done := True
        req <> b.io.req
        b.io.rsp <> rsp
        b
      }

      val socArea = hostCd {
        val soc = new UartSoC(
          acceleratorFactory = () => new Accelerator(I8(), Seq(28, 28, 1), spec, axiConfig = axiCfg, engineConfig = engCfg),
          clkFreq            = BigInt(hostFreqHz),
          baudRate           = BigInt(simBaud),
          axiConfig          = axiCfg,
          memoryWords        = 0,
          externalDram       = true
        )
        soc.io.resetN := resetN
        soc.io.uartRx := uartRx
        uartTx        := soc.io.uartTx

        val axiToBurst = new ddr3.Axi4ToDdrBurst(axiCfg, burstCfg)
        axiToBurst.io.axi <> soc.io.ddrMaster

        val cmdCc = new StreamFifoCC(ddr3.DdrBurstCmd(burstCfg), 4, hostCd, coreCd)
        cmdCc.io.push   <> axiToBurst.io.burst.cmd
        bridge.io.bus.cmd <> cmdCc.io.pop

        val wCc = new StreamFifoCC(ddr3.DdrBurstWData(burstCfg), 8, hostCd, coreCd)
        wCc.io.push         <> axiToBurst.io.burst.wdata
        bridge.io.bus.wdata <> wCc.io.pop

        val rCc = new StreamFifoCC(Bits(burstCfg.wordBits bits), 8, coreCd, hostCd)
        rCc.io.push              <> bridge.io.bus.rdata
        axiToBurst.io.burst.rdata <> rCc.io.pop
        soc
      }
    }

    SimConfig.withVerilator.compile(new Async67UartDdr3Top).doSim { dut =>
      val clkHost = ClockDomain(dut.hostClk)
      val clkDdr  = ClockDomain(dut.ddrClk)
      clkHost.forkStimulus(18519) // 54.00 MHz (ps)
      clkDdr.forkStimulus(13168)  // 75.94 MHz (ps)

      dut.resetN #= false
      dut.uartRx #= true
      dut.req.ready #= true
      dut.rsp.valid #= false
      dut.rsp.payload.rdata #= 0
      clkHost.waitSampling(10)
      dut.resetN #= true
      clkHost.waitSampling(300) // BOOT POR (255 cycles)

      val ddrMem = mutable.Map[BigInt, BigInt]()
      spawnDdr3BehavioralSlave(clkDdr, dut.req, dut.rsp, ddrMem, realisticStalls = true, seed = 0x9ABCL)

      val cyclesPerBit = 16
      def sendByte(b: Int): Unit = {
        dut.uartRx #= false
        clkHost.waitSampling(cyclesPerBit)
        for (i <- 0 until 8) {
          dut.uartRx #= (((b >> i) & 1) != 0)
          clkHost.waitSampling(cyclesPerBit)
        }
        dut.uartRx #= true
        clkHost.waitSampling(cyclesPerBit)
      }
      def recvByte(): Int = {
        var waitCycles = 0
        while (dut.uartTx.toBoolean && waitCycles < cyclesPerBit * 5000) {
          clkHost.waitSampling()
          waitCycles += 1
        }
        assert(!dut.uartTx.toBoolean, "UART TX start bit timeout")
        clkHost.waitSampling(cyclesPerBit + cyclesPerBit / 2)
        var v = 0
        for (i <- 0 until 8) {
          if (dut.uartTx.toBoolean) v |= (1 << i)
          clkHost.waitSampling(cyclesPerBit)
        }
        v
      }
      def writeCmd(addr: Int, data: Array[Byte]): Unit = {
        val padded = if (data.length % 16 == 0) data else data ++ Array.fill(16 - (data.length % 16))(0.toByte)
        sendByte(0x57) // 'W'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((padded.length >> (8 * b)) & 0xFF)
        for (byte <- padded) sendByte(byte & 0xFF)
        clkHost.waitSampling(100)
      }
      def csrCmd(addr: Int, value: Int): Unit = {
        sendByte(0x43) // 'C'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((value >> (8 * b)) & 0xFF)
        clkHost.waitSampling(40)
      }

      sendByte(0x56) // 'V'
      assert(recvByte() == 1, "Expected protocol version 1")

      writeCmd(0x10000, imgBytes)
      writeCmd(0x20000, blob)

      def dumpWord(addr: Int): Array[Byte] = {
        sendByte(0x44)
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        (0 until 16).map(_ => recvByte().toByte).toArray
      }
      assert(dumpWord(0x10000).sameElements(imgBytes.take(16)), "Async DDR3 'D' readback mismatch at 0x10000")
      assert(dumpWord(0x20000).sameElements(blob.take(16)), "Async DDR3 'D' readback mismatch at 0x20000")

      csrCmd(0x08, 0x10000)
      csrCmd(0x0C, 0x20000)
      csrCmd(0x00, 0x01)
      clkHost.waitSampling(60000)

      sendByte(0x52) // 'R'
      val got = (0 until 10).map { _ =>
        val raw = recvByte()
        if (raw >= 128) raw - 256 else raw
      }
      println(s"[Async54UartDdr3E2E] got=$got expected=$expected")
      assert(got == expected, s"Async 54.0 MHz UartSoC DDR3 E2E mismatch: got=$got expected=$expected")
    }
  }
}
