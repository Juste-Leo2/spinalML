// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.bus.amba4.axi.{Axi4CC, Axi4Config}
import spinalML.examples.Mnistw4a8
import spinalML.dtypes.{BF16, FP8_E4M3, I4, I16, I8}
import spinalML.nn.{Accelerator, AvgPool1D, Cast, Conv1D, Conv2D, Flatten, Linear, MaxPool2D, ReLU, Requantize}
import spinalML.replica.{ModelReplica, WeightMemoryLayout}
import spinalML.Target

/**
 * Elaboration of the reference UART SoC top (UartSoC.v, used by
 * tests/python/test_uart_soc.py). Same configuration as UartSoCGen and the
 * reference top.v: 64-bit AXI beats, 27 MHz @ 115200, MNIST W4A8.
 */
class UartSoCTest extends AnyFunSuite {
  test("uart_soc_toplevel (FPGA default with BOOT reset)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val report = SpinalConfig(
      headerWithDate = true,
      rtlHeader = "/* spinalML | Copyright (c) 2026 Léonard Adamo (Juste-Leo2) | SPDX-License-Identifier: MIT */"
    ).generateVerilog(new UartSoC(() => new Mnistw4a8(axiConfig = cfg), axiConfig = cfg, target = Target.FPGA()))

    // FPGA target includes BOOT clock domain / power-on reset logic
    assert(report.toplevel.isInstanceOf[UartSoC[_]])
  }

  test("uart_soc_toplevel (ASIC target without BOOT reset, SramAsicAdapter)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val report = SpinalConfig(
      headerWithDate = true,
      rtlHeader = "/* spinalML | Copyright (c) 2026 Léonard Adamo (Juste-Leo2) | SPDX-License-Identifier: MIT */"
    ).generateVerilog(new UartSoC(() => new Mnistw4a8(axiConfig = cfg), axiConfig = cfg, target = Target.ASIC()))

    val soc = report.toplevel.asInstanceOf[UartSoC[_]]
    assert(soc.target.isAsic, "Target should be ASIC")
    assert(soc.soc.mem.isInstanceOf[spinalML.memory.SramAsicAdapter], "ASIC target must select SramAsicAdapter by default")
  }

  test("uart_soc_toplevel refuses non-8-bit output elements") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val ex = intercept[Exception] {
      SpinalConfig().generateVerilog {
        new UartSoC(
          acceleratorFactory = () => new Accelerator(
            dataType = BF16(),
            inputShape = Seq(4, 4, 1),
            modelSpec = Seq(Flatten()),
            axiConfig = cfg
          ),
          axiConfig = cfg,
          target = Target.FPGA()
        )
      }
    }
    val msg = Option(ex.getMessage).getOrElse("") + Option(ex.getCause).map(_.getMessage).getOrElse("")
    assert(msg.contains("8-bit"),
      s"Elaboration must reject 16-bit logits with a clear message, got: $ex / ${ex.getCause}")
  }

  test("uart_soc 128-bit DdrAdapter + Axi4ToDdrBurst + StreamFifoCC + Ddr3BurstBridge E2E (Universal1DDemo)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg = ddr3.Ddr3Config.simulation()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = 128)
    val modelSpec = Seq(
      Conv1D(inChannels = 2, outChannels = 2, kernelSize = 3, customType = Some(I16())),
      AvgPool1D(poolSize = 2, stride = 2),
      ReLU(),
      Flatten(),
      Linear(inFeatures = 6, outFeatures = 2, customType = Some(I16())),
      Requantize(shift = 1, targetType = I8())
    )
    val inputShape = Seq(8, 2)

    // Fast UART baud for simulation while keeping TangPrimer20kDdr3SoC clock structure (27 MHz -> 75.94 MHz)
    class SimTop extends Component {
      val socClk   = in Bool()
      val ddrClk   = in Bool()
      val resetN   = in Bool()
      val uartRx   = in Bool()
      val uartTx   = out Bool()
      val req      = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp      = slave Flow(ddr3.Ddr3Rsp())

      val hostCd = ClockDomain(socClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))
      val coreCd = ClockDomain(ddrClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))

      val bridge = coreCd {
        val b = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg)
        b.io.init_done := True
        req <> b.io.req
        b.io.rsp <> rsp
        b
      }

      val socArea = hostCd {
        val soc = new UartSoC(
          acceleratorFactory = () => new Accelerator(I8(), inputShape, modelSpec, axiConfig = cfg),
          clkFreq = 27000000,
          baudRate = 1152000, // 23 cycles/bit -> fast simulation
          axiConfig = cfg,
          memoryWords = 0,
          externalDram = true
        )
        soc.io.resetN := resetN
        soc.io.uartRx := uartRx
        uartTx := soc.io.uartTx

        val axiToBurst = new ddr3.Axi4ToDdrBurst(cfg, burstCfg)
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

    var weightBytes: Array[Byte] = null
    var imageBytes: Array[Byte] = null
    var expected: Seq[Int] = null

    SimConfig.withVerilator.compile {
      val dut = new SimTop()
      val packed = WeightMemoryLayout.buildDeterministicWeights(modelSpec, I8(), cfg)
      val inInts = (0 until inputShape.product).map(idx => (((idx * 7 + 3) % 15) - 7).toLong)
      val imgWords = spinalML.harness.MemoryHarness.packBytes(inInts.map(_.toInt))
      expected = ModelReplica.forwardWithTrace(modelSpec, inputShape, ModelReplica.IntTensor(inputShape, inInts, 8), packed).logits.map(_.toInt)
      def wordsToBytes(words: Seq[BigInt]): Array[Byte] = words.flatMap(w => (0 until 8).map(b => ((w >> (8 * b)) & 0xFF).toByte)).toArray
      weightBytes = wordsToBytes(packed.words)
      imageBytes = wordsToBytes(imgWords)
      dut
    }.doSim { dut =>
      val clkSoc = ClockDomain(dut.socClk)
      val clkDdr = ClockDomain(dut.ddrClk)
      clkSoc.forkStimulus(37037) // 27 MHz (ps)
      clkDdr.forkStimulus(13168) // 75.94 MHz (ps)

      dut.resetN #= false
      dut.uartRx #= true
      dut.req.ready #= true
      dut.rsp.valid #= false
      dut.rsp.payload.rdata #= 0
      clkSoc.waitSampling(10)
      dut.resetN #= true
      clkSoc.waitSampling(300) // wait for BOOT POR (255 cycles)

      // 128-bit behavioral DDR3 block memory
      val mem = scala.collection.mutable.Map[BigInt, BigInt]()
      fork {
        while (true) {
          clkDdr.waitSampling()
          dut.rsp.valid #= false
          if (dut.req.valid.toBoolean && dut.req.ready.toBoolean) {
            val addr = dut.req.payload.addr.toBigInt
            if (dut.req.payload.write.toBoolean) {
              val wdata = dut.req.payload.wdata.toBigInt
              val wstrb = dut.req.payload.wstrb.toInt
              val old = mem.getOrElse(addr, BigInt(0))
              var nw = old
              for (b <- 0 until 16) {
                if (((wstrb >> b) & 1) != 0) {
                  val mask = BigInt(0xFF) << (8 * b)
                  nw = (nw & ~mask) | (wdata & mask)
                }
              }
              mem(addr) = nw
              println(f"[SIM DDR WR] blk=0x$addr%x wstrb=0x$wstrb%04x data=0x$nw%032x")
            } else {
              val rdata = mem.getOrElse(addr, BigInt(0))
              println(f"[SIM DDR RD] blk=0x$addr%x data=0x$rdata%032x")
              dut.rsp.valid #= true
              dut.rsp.payload.rdata #= rdata
            }
          }
        }
      }

      val cyclesPerBit = 27000000 / 1152000 // 23
      def sendByte(b: Int): Unit = {
        dut.uartRx #= false
        clkSoc.waitSampling(cyclesPerBit)
        for (i <- 0 until 8) {
          dut.uartRx #= (((b >> i) & 1) != 0)
          clkSoc.waitSampling(cyclesPerBit)
        }
        dut.uartRx #= true
        clkSoc.waitSampling(cyclesPerBit)
      }
      def recvByte(): Int = {
        var waitCycles = 0
        while (dut.uartTx.toBoolean && waitCycles < cyclesPerBit * 5000) {
          clkSoc.waitSampling()
          waitCycles += 1
        }
        assert(!dut.uartTx.toBoolean, "UART TX start bit timeout")
        clkSoc.waitSampling(cyclesPerBit + cyclesPerBit / 2)
        var v = 0
        for (i <- 0 until 8) {
          if (dut.uartTx.toBoolean) v |= (1 << i)
          clkSoc.waitSampling(cyclesPerBit)
        }
        v
      }
      def writeCmd(addr: Int, data: Array[Byte]): Unit = {
        sendByte(0x57) // 'W'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((data.length >> (8 * b)) & 0xFF)
        for (byte <- data) sendByte(byte & 0xFF)
        clkSoc.waitSampling(50)
      }
      def csrCmd(addr: Int, value: Int): Unit = {
        sendByte(0x43) // 'C'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((value >> (8 * b)) & 0xFF)
        clkSoc.waitSampling(20)
      }

      sendByte(0x56) // 'V'
      val ver = recvByte()
      assert(ver == 1, s"Expected version 1, got $ver")

      writeCmd(0x10000, imageBytes)
      writeCmd(0x20000, weightBytes)
      def dumpWord(addr: Int): Array[Byte] = {
        sendByte(0x44) // 'D'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        (0 until 16).map(_ => recvByte().toByte).toArray
      }
      val rdImg = dumpWord(0x10000)
      val rdW0  = dumpWord(0x20000)
      assert(rdImg.sameElements(imageBytes), s"DDR3 'D' readback mismatch at 0x10000")
      assert(rdW0.sameElements(weightBytes.take(16)), s"DDR3 'D' readback mismatch at 0x20000")
      csrCmd(0x08, 0x10000)
      csrCmd(0x0C, 0x20000)
      csrCmd(0x00, 0x01)
      clkSoc.waitSampling(500)

      sendByte(0x52) // 'R'
      val got = (0 until 2).map(_ => {
        val raw = recvByte()
        if (raw > 127) raw - 256 else raw
      })
      println(s"[SIM RESULT] got=$got expected=$expected")
      assert(got == expected, s"128-bit DDR3 E2E mismatch: got $got expected $expected")
    }
  }

  test("uart_soc 128-bit BramAdapter E2E (generic 1D accelerator, non-16B-aligned writes)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val modelSpec = Seq(
      Conv1D(inChannels = 2, outChannels = 2, kernelSize = 3, customType = Some(I16())),
      AvgPool1D(poolSize = 2, stride = 2),
      ReLU(),
      Flatten(),
      Linear(inFeatures = 6, outFeatures = 2, customType = Some(I16())),
      Requantize(shift = 1, targetType = I8())
    )
    val inputShape = Seq(8, 2)

    var weightBytes: Array[Byte] = null
    var imageBytes: Array[Byte] = null
    var expected: Seq[Int] = null

    SimConfig.withVerilator.compile {
      val dut = new UartSoC(
        acceleratorFactory = () => new Accelerator(I8(), inputShape, modelSpec, axiConfig = cfg),
        clkFreq            = 27000000,
        baudRate           = 1152000,
        axiConfig          = cfg,
        memoryWords        = 2048,
        target             = Target.FPGA(),
        externalDram       = false
      )
      val packed   = WeightMemoryLayout.buildDeterministicWeights(modelSpec, I8(), cfg)
      val inInts   = (0 until inputShape.product).map(idx => (((idx * 5 + 1) % 15) - 7).toLong)
      val imgWords = spinalML.harness.MemoryHarness.packBytes(inInts.map(_.toInt))
      expected     = ModelReplica.forwardWithTrace(modelSpec, inputShape, ModelReplica.IntTensor(inputShape, inInts, 8), packed).logits.map(_.toInt)
      def wordsToBytes(words: Seq[BigInt]): Array[Byte] = words.flatMap(w => (0 until 8).map(b => ((w >> (8 * b)) & 0xFF).toByte)).toArray
      weightBytes  = wordsToBytes(packed.words)
      imageBytes   = wordsToBytes(imgWords)
      dut
    }.doSim { dut =>
      val clk = dut.clockDomain
      clk.forkStimulus(37037)
      dut.io.resetN #= false
      dut.io.uartRx #= true
      clk.waitSampling(10)
      dut.io.resetN #= true
      clk.waitSampling(300) // wait for BOOT POR (255 cycles)

      val cyclesPerBit = 27000000 / 1152000
      def sendByte(b: Int): Unit = {
        dut.io.uartRx #= false
        clk.waitSampling(cyclesPerBit)
        for (i <- 0 until 8) {
          dut.io.uartRx #= (((b >> i) & 1) != 0)
          clk.waitSampling(cyclesPerBit)
        }
        dut.io.uartRx #= true
        clk.waitSampling(cyclesPerBit)
      }
      def recvByte(): Int = {
        var waitCycles = 0
        while (dut.io.uartTx.toBoolean && waitCycles < cyclesPerBit * 5000) {
          clk.waitSampling()
          waitCycles += 1
        }
        assert(!dut.io.uartTx.toBoolean, "UART TX start bit timeout")
        clk.waitSampling(cyclesPerBit + cyclesPerBit / 2)
        var v = 0
        for (i <- 0 until 8) {
          if (dut.io.uartTx.toBoolean) v |= (1 << i)
          clk.waitSampling(cyclesPerBit)
        }
        v
      }
      def writeCmd(addr: Int, data: Array[Byte]): Unit = {
        sendByte(0x57) // 'W'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((data.length >> (8 * b)) & 0xFF)
        for (byte <- data) sendByte(byte & 0xFF)
        clk.waitSampling(50)
      }
      def csrCmd(addr: Int, value: Int): Unit = {
        sendByte(0x43) // 'C'
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((value >> (8 * b)) & 0xFF)
        clk.waitSampling(20)
      }

      sendByte(0x56) // 'V'
      assert(recvByte() == 1)

      // Split at a 16-byte beat boundary and test a partial-length (<16 B) final UART 'W' write
      writeCmd(0x10000, imageBytes)
      val splitAt = if (weightBytes.length > 16) 16 else 0
      if (splitAt > 0) {
        writeCmd(0x20000, weightBytes.slice(0, splitAt))
      }
      writeCmd(0x20000 + splitAt, weightBytes.slice(splitAt, weightBytes.length))
      // Partial-beat (<16B) UART 'W' into unused scratch slot ensures BramAdapter byte-strobe termination
      writeCmd(0x10800, Array[Byte](1, 2, 3, 4, 5))

      csrCmd(0x08, 0x10000)
      csrCmd(0x0C, 0x20000)
      csrCmd(0x00, 0x01)
      clk.waitSampling(500)

      sendByte(0x52) // 'R'
      val got = (0 until 2).map { _ =>
        val raw = recvByte()
        if (raw > 127) raw - 256 else raw
      }
      println(s"[BRAM 128-BIT SIM] got=$got expected=$expected")
      assert(got == expected, s"128-bit BramAdapter E2E mismatch: got $got expected $expected")
    }
  }

  test("uart_soc 128-bit MNIST W4A8 E2E (Axi4ToDdrBurst + StreamFifoCC + Ddr3BurstBridge)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg = ddr3.Ddr3Config.simulation()
    val burstCfg = ddr3.Ddr3Lite.defaultBurstConfig(wordBits = 128)
    val modelSpec = Seq(
      Conv2D(inChannels = 1, outChannels = 2, kernelSize = 5, customType = Some(I16()), customWeightType = Some(I4()), weightLanes = 5),
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2),
      Cast(FP8_E4M3(), runtimeScale = true),
      Flatten(),
      Linear(inFeatures = 288, outFeatures = 10, customWeightType = Some(FP8_E4M3()), weightLanes = 4)
    )
    val inputShape = Seq(28, 28, 1)

    class SimTop extends Component {
      val socClk   = in Bool()
      val ddrClk   = in Bool()
      val resetN   = in Bool()
      val uartRx   = in Bool()
      val uartTx   = out Bool()
      val req      = master Stream(ddr3.Ddr3Req(ddrCfg))
      val rsp      = slave Flow(ddr3.Ddr3Rsp())

      val hostCd = ClockDomain(socClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))
      val coreCd = ClockDomain(ddrClk, reset = !resetN, config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH))

      val bridge = coreCd {
        val b = new ddr3.Ddr3BurstBridge(burstCfg, ddrCfg)
        b.io.init_done := True
        req <> b.io.req
        b.io.rsp <> rsp
        b
      }

      val socArea = hostCd {
        val soc = new UartSoC(
          acceleratorFactory = () => new Accelerator(I8(), inputShape, modelSpec, axiConfig = cfg, temporal = 16),
          clkFreq = 27000000,
          baudRate = 1152000,
          axiConfig = cfg,
          memoryWords = 0,
          externalDram = true
        )
        soc.io.resetN := resetN
        soc.io.uartRx := uartRx
        uartTx := soc.io.uartTx

        val axiToBurst = new ddr3.Axi4ToDdrBurst(cfg, burstCfg)
        axiToBurst.io.axi <> soc.io.ddrMaster

        val cmdCc = new StreamFifoCC(ddr3.DdrBurstCmd(burstCfg), 4, hostCd, coreCd)
        cmdCc.io.push <> axiToBurst.io.burst.cmd
        bridge.io.bus.cmd <> cmdCc.io.pop

        val wCc = new StreamFifoCC(ddr3.DdrBurstWData(burstCfg), 8, hostCd, coreCd)
        wCc.io.push <> axiToBurst.io.burst.wdata
        bridge.io.bus.wdata <> wCc.io.pop

        val rCc = new StreamFifoCC(Bits(burstCfg.wordBits bits), 8, coreCd, hostCd)
        rCc.io.push <> bridge.io.bus.rdata
        axiToBurst.io.burst.rdata <> rCc.io.pop
        soc
      }
    }

    var weightBytes: Array[Byte] = null
    var imageBytes: Array[Byte] = null
    var expected: Seq[Int] = null

    SimConfig.withVerilator.compile {
      val dut = new SimTop()
      val packed = WeightMemoryLayout.buildDeterministicWeights(modelSpec, I8(), cfg)
      println(s"[MNIST 128] totalBytes=${packed.totalBytes} layers=" + packed.layers.map(l => s"${l.name}(w=${l.weightOffset},b=${l.biasOffset})").mkString(","))
      val inInts = (0 until inputShape.product).map(idx => (((idx * 7 + 3) % 15) - 7).toLong)
      val imgWords = spinalML.harness.MemoryHarness.packBytes(inInts.map(_.toInt))
      expected = ModelReplica.forwardWithTrace(modelSpec, inputShape, ModelReplica.IntTensor(inputShape, inInts, 8), packed).logits.map { v =>
        val f = spinalML.replica.HWArithmetic.fromDouble(v, 4, 3)
        val raw = (if (f.s) 0x80 else 0) | ((f.e & 0xF) << 3) | (f.m & 0x7)
        raw
      }
      def wordsToBytes(words: Seq[BigInt]): Array[Byte] = words.flatMap(w => (0 until 8).map(b => ((w >> (8 * b)) & 0xFF).toByte)).toArray
      weightBytes = wordsToBytes(packed.words)
      imageBytes = wordsToBytes(imgWords)
      dut
    }.doSim { dut =>
      val clkSoc = ClockDomain(dut.socClk)
      val clkDdr = ClockDomain(dut.ddrClk)
      clkSoc.forkStimulus(37037)
      clkDdr.forkStimulus(13168)

      dut.resetN #= false
      dut.uartRx #= true
      dut.req.ready #= true
      dut.rsp.valid #= false
      dut.rsp.payload.rdata #= 0
      clkSoc.waitSampling(10)
      dut.resetN #= true
      clkSoc.waitSampling(300)

      val mem = scala.collection.mutable.Map[BigInt, BigInt]()
      fork {
        while (true) {
          clkDdr.waitSampling()
          dut.rsp.valid #= false
          if (dut.req.valid.toBoolean && dut.req.ready.toBoolean) {
            val addr = dut.req.payload.addr.toBigInt
            if (dut.req.payload.write.toBoolean) {
              val wdata = dut.req.payload.wdata.toBigInt
              val wstrb = dut.req.payload.wstrb.toInt
              val old = mem.getOrElse(addr, BigInt(0))
              var nw = old
              for (b <- 0 until 16) {
                if (((wstrb >> b) & 1) != 0) {
                  val mask = BigInt(0xFF) << (8 * b)
                  nw = (nw & ~mask) | (wdata & mask)
                }
              }
              mem(addr) = nw
            } else {
              dut.rsp.valid #= true
              dut.rsp.payload.rdata #= mem.getOrElse(addr, BigInt(0))
            }
          }
        }
      }

      val cyclesPerBit = 27000000 / 1152000
      def sendByte(b: Int): Unit = {
        dut.uartRx #= false
        clkSoc.waitSampling(cyclesPerBit)
        for (i <- 0 until 8) {
          dut.uartRx #= (((b >> i) & 1) != 0)
          clkSoc.waitSampling(cyclesPerBit)
        }
        dut.uartRx #= true
        clkSoc.waitSampling(cyclesPerBit)
      }
      def recvByte(): Int = {
        var waitCycles = 0
        while (dut.uartTx.toBoolean && waitCycles < cyclesPerBit * 5000) {
          clkSoc.waitSampling()
          waitCycles += 1
        }
        assert(!dut.uartTx.toBoolean, "UART TX start bit timeout")
        clkSoc.waitSampling(cyclesPerBit + cyclesPerBit / 2)
        var v = 0
        for (i <- 0 until 8) {
          if (dut.uartTx.toBoolean) v |= (1 << i)
          clkSoc.waitSampling(cyclesPerBit)
        }
        v
      }
      def writeCmd(addr: Int, data: Array[Byte]): Unit = {
        sendByte(0x57)
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((data.length >> (8 * b)) & 0xFF)
        for (byte <- data) sendByte(byte & 0xFF)
        clkSoc.waitSampling(50)
      }
      def csrCmd(addr: Int, value: Int): Unit = {
        sendByte(0x43)
        for (b <- 0 until 4) sendByte((addr >> (8 * b)) & 0xFF)
        for (b <- 0 until 4) sendByte((value >> (8 * b)) & 0xFF)
        clkSoc.waitSampling(20)
      }

      sendByte(0x56)
      assert(recvByte() == 1)
      writeCmd(0x10000, imageBytes)
      writeCmd(0x20000, weightBytes)
      csrCmd(0x08, 0x10000)
      csrCmd(0x0C, 0x20000)
      csrCmd(0x30, 0x38)
      csrCmd(0x00, 0x01)
      clkSoc.waitSampling(10000)
      sendByte(0x52)
      val got = (0 until 10).map(_ => recvByte())
      println(s"[MNIST 128 SIM] got=${got.map(b => f"0x$b%02x")} expected=${expected.map(b => f"0x$b%02x")}")
      assert(got == expected, s"MNIST 128-bit E2E mismatch: got=$got expected=$expected")
    }
  }
}
