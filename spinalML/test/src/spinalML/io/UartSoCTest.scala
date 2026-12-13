// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.bus.amba4.axi.{Axi4CC, Axi4Config}
import spinalML.examples.Mnistw4a8
import spinalML.dtypes.{BF16, I16, I8}
import spinalML.nn.{Accelerator, AvgPool1D, Conv1D, Flatten, Linear, ReLU, Requantize}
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

  test("uart_soc 128-bit DdrAdapter + Axi4CC + Ddr3Axi4Bridge E2E (Universal1DDemo)") {
    val cfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val ddrCfg = ddr3.Ddr3Config.simulation()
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
        val b = new ddr3.Ddr3Axi4Bridge(cfg, ddrCfg)
        b.io.init_done := True
        req <> b.io.req
        b.io.rsp <> rsp
        b
      }
      val cc = new Axi4CC(cfg, hostCd, coreCd, 8, 8, 16, 16, 8)
      cc.io.output <> bridge.io.axi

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
        cc.io.input <> soc.io.ddrMaster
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
}
