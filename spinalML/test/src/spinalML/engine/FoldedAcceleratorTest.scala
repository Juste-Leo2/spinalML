// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.bus.amba4.axi.{Axi4, Axi4Config}
import spinal.lib.bus.amba4.axi.sim.{AxiMemorySim, AxiMemorySimConfig}
import spinalML.dtypes.{I4, I8}
import spinalML.examples.Mnistw4a8Weights
import spinalML.harness.{ChaosDut, DramChaosConfig, DramChaosInterposer, MemoryHarness, StreamingHarness, UniversalTestHarness}
import spinalML.io.TangPrimer20kDdr3SoC
import spinalML.nn._

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

class FoldedAcceleratorTest extends AnyFunSuite {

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

  private def bytesToWords(bytes: Array[Byte], wordBytes: Int): Seq[BigInt] = {
    val nWords = (bytes.length + wordBytes - 1) / wordBytes
    for (w <- 0 until nWords) yield {
      var v = BigInt(0)
      for (b <- 0 until wordBytes) {
        val idx = w * wordBytes + b
        val byteVal = if (idx < bytes.length) (bytes(idx) & 0xFF) else 0
        v |= (BigInt(byteVal) << (b * 8))
      }
      v
    }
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
    (spec, paramsMap, plan, blob, convW, convB, fcW, fcB)
  }

  private def mnistGolden(
    img: Array[Array[Int]],
    convW: Seq[Int],
    convB: Seq[Int],
    fcW: Seq[Int],
    fcB: Seq[Int],
    shift0: Int = 9,
    shift1: Int = 10
  ): Seq[Double] = {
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
      clampI8(refRneShift((acc + fcB(oc)) * 140L, shift1)).toDouble
    }
  }

  test("Accelerator(GemmFolded): UniversalTestHarness bit-exact + DramChaos stress on MNIST W4A8") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val (spec, paramsMap, _, blob, convW, convB, fcW, fcB) = buildMnistCase(axiCfg, engCfg)

    val rng = new Random(0xC0DE)
    val img = Array.fill(28, 28)(rng.nextInt(121) - 60)
    val imgBytes = (for (y <- 0 until 28; x <- 0 until 28) yield (img(y)(x) & 0xFF).toByte).toArray
    val expected = mnistGolden(img, convW, convB, fcW, fcB)

    val wWords   = bytesToWords(blob, 8)
    val imgWords = bytesToWords(imgBytes, 8)

    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(),
        inputShape = Seq(28, 28, 1),
        modelSpec = spec,
        axiConfig = axiCfg,
        engineConfig = engCfg,
        foldedParams = paramsMap
      )
    )

    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = wWords,
      imageWords = imgWords,
      expectedLogits = Some(expected),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 50000
    )

    // Verify DramChaos stress top against UniversalTestHarness.runStress
    val stressCompiled = SimConfig.compile(new Component with ChaosDut {
      val dut = new Accelerator(
        dataType = I8(),
        inputShape = Seq(28, 28, 1),
        modelSpec = spec,
        axiConfig = axiCfg,
        engineConfig = engCfg,
        foldedParams = paramsMap
      )
      val chaos = DramChaosInterposer(axiCfg, DramChaosConfig.heavy(seed = 7))
      val io = new Bundle {
        val axiMaster = master(Axi4(axiCfg))
        val ctrlBus   = slave(cloneOf(dut.io.ctrlBus))
        val outStream = master(cloneOf(dut.io.outStream))
      }
      chaos.io.dutSide <> dut.io.axiMaster
      io.axiMaster     <> chaos.io.memSide
      dut.io.ctrlBus   <> io.ctrlBus
      io.outStream     <> dut.io.outStream

      override def memAxi: Axi4 = io.axiMaster
      override def ctrlAxi = io.ctrlBus
      override def outShape: Seq[Int] = dut.io.outStream.shape
      override def outLanes: Int = dut.io.outStream.lanes
      override def setOutReady(v: Boolean): Unit = { io.outStream.stream.ready #= v }
      override def outValid: Boolean = io.outStream.stream.valid.toBoolean
      override def outPayload(lane: Int): Data = io.outStream.stream.payload(lane)
    })

    UniversalTestHarness.runStress(
      compiled = stressCompiled,
      weightsWords = wWords,
      imageWords = imgWords,
      expectedLogits = Some(expected),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 120000
    )
  }

  test("Accelerator(GemmFolded): Continuous RUN auto-advance (CSR 0x1C), TILE_CNT (0x18), STOP, and DDR write-back (0x20/0x24)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val engCfg = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = 4,
      macK = 4,
      vecLanes = 2,
      tileMax = (16, 16, 32),
      onChipSramBudgetBytes = 16384
    )
    val rng = new Random(0x1234)
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(1, 2, kernelSize = 3, customWeightType = Some(I4())),
      ReLU(),
      Flatten(),
      Linear(8, 3, customWeightType = Some(I4()))
    )
    val convW = Seq.fill(2 * 9)(signExtend4(rng.nextInt(16)))
    val convB = Seq(5, -7)
    val fcW   = Seq.fill(3 * 8)(signExtend4(rng.nextInt(16)))
    val fcB   = Seq(1, -2, 4)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = convW, biasesInt = convB, scaleMuls = Seq(128, 128), shift = 7, isW4 = true),
      3 -> FoldedLayerParams(weightsInt = fcW,   biasesInt = fcB,   scaleMuls = Seq.fill(3)(128), shift = 8, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(4, 4, 1), spec, paramsMap, engCfg, axiCfg.dataWidth)
    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val wWords = bytesToWords(blob, 8)

    val numFrames = 3
    val frames = for (f <- 0 until numFrames) yield Array.fill(4, 4)(rng.nextInt(81) - 40)
    def evalToy(img: Array[Array[Int]]): Seq[Int] = {
      val cOut = Array.ofDim[Int](2, 2, 2)
      for (y <- 0 until 2; x <- 0 until 2; oc <- 0 until 2) {
        var acc = 0L
        for (ky <- 0 until 3; kx <- 0 until 3) acc += img(y + ky)(x + kx).toLong * convW(oc * 9 + ky * 3 + kx).toLong
        var q = refRneShift((acc + convB(oc)) * 128L, 7)
        if (q < 0) q = 0
        cOut(y)(x)(oc) = clampI8(q)
      }
      val flat = for (y <- 0 until 2; x <- 0 until 2; c <- 0 until 2) yield cOut(y)(x)(c)
      for (oc <- 0 until 3) yield {
        var acc = 0L
        for (k <- 0 until 8) acc += flat(k).toLong * fcW(oc * 8 + k).toLong
        clampI8(refRneShift((acc + fcB(oc)) * 128L, 8))
      }
    }
    val oracles = frames.map(evalToy)

    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(),
        inputShape = Seq(4, 4, 1),
        modelSpec = spec,
        axiConfig = axiCfg,
        engineConfig = engCfg,
        foldedParams = paramsMap
      )
    )

    // 1. Continuous RUN auto-advance -> STOP -> TILE_CNT == 3
    compiled.doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      val memSim = AxiMemorySim(dut.io.axiMaster, dut.clockDomain, AxiMemorySimConfig(maxOutstandingReads = 8))
      memSim.start()

      val imgBase = 0x10000L
      val weightBase = 0x20000L
      MemoryHarness.writeWords(memSim.memory, weightBase, wWords)
      for ((img, f) <- frames.zipWithIndex) {
        val rawBytes = (for (y <- 0 until 4; x <- 0 until 4) yield (img(y)(x) & 0xFF).toByte).toArray
        MemoryHarness.writeWords(memSim.memory, imgBase + f * 16L, bytesToWords(rawBytes, 8))
      }

      dut.io.ctrlBus.aw.valid #= false
      dut.io.ctrlBus.w.valid  #= false
      dut.io.ctrlBus.ar.valid #= false
      dut.io.ctrlBus.b.ready  #= false
      dut.io.ctrlBus.r.ready  #= false
      dut.io.outStream.stream.ready #= true
      dut.clockDomain.waitSampling(5)

      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x08, imgBase)
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x0C, weightBase)
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x1C, 1) // RUN = 1
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x00, 1) // START

      val allOut = ArrayBuffer[Seq[Int]]()
      val curOut = ArrayBuffer[Int]()
      var cyc = 0
      var stopSent = false
      while (allOut.length < numFrames && cyc < 50000) {
        if (dut.io.outStream.stream.valid.toBoolean && dut.io.outStream.stream.ready.toBoolean) {
          val raw = dut.io.outStream.stream.payload(0).asInstanceOf[SInt].toBigInt.toInt
          curOut += ((raw << 24) >> 24)
          if (curOut.length == 3) {
            allOut += curOut.toVector
            curOut.clear()
            if (!stopSent && allOut.length == 2) {
              StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x1C, 0) // STOP after in-flight frame 2
              stopSent = true
            }
          }
        }
        dut.clockDomain.waitSampling()
        cyc += 1
      }
      assert(allOut.length == numFrames, s"Expected $numFrames frames, got ${allOut.length}")
      for (f <- 0 until numFrames) {
        assert(allOut(f) == oracles(f), s"Frame $f mismatch: got=${allOut(f)} exp=${oracles(f)}")
      }
      val tileCnt = StreamingHarness.readAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x18)
      assert(tileCnt == numFrames, s"Expected TILE_CNT=$numFrames, got $tileCnt")
      dut.clockDomain.waitSampling(40)
      assert(!dut.io.outStream.stream.valid.toBoolean, "Unexpected output after STOP")
    }

    // 2. DDR write-back via CSR 0x20 OUT_ADDR + CSR 0x24 OUT_CTRL = 1
    compiled.doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      val memSim = AxiMemorySim(dut.io.axiMaster, dut.clockDomain, AxiMemorySimConfig(maxOutstandingReads = 8))
      memSim.start()

      val imgBase = 0x10000L
      val weightBase = 0x20000L
      val outBase = 0x30000L
      MemoryHarness.writeWords(memSim.memory, weightBase, wWords)
      val rawBytes = (for (y <- 0 until 4; x <- 0 until 4) yield (frames.head(y)(x) & 0xFF).toByte).toArray
      MemoryHarness.writeWords(memSim.memory, imgBase, bytesToWords(rawBytes, 8))

      dut.io.ctrlBus.aw.valid #= false
      dut.io.ctrlBus.w.valid  #= false
      dut.io.ctrlBus.ar.valid #= false
      dut.io.ctrlBus.b.ready  #= false
      dut.io.ctrlBus.r.ready  #= false
      dut.io.outStream.stream.ready #= true
      dut.clockDomain.waitSampling(5)

      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x08, imgBase)
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x0C, weightBase)
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x20, outBase)
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x24, 1) // writeToDdr = 1
      StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x00, 1) // START

      var done = false
      var cyc = 0
      while (!done && cyc < 50000) {
        dut.clockDomain.waitSampling()
        val st = StreamingHarness.readAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x04)
        if ((st & 1) != 0) done = true
        cyc += 1
      }
      assert(done, "DDR write-back inference timed out")
      for (oc <- 0 until 3) {
        val b = memSim.memory.read(outBase + oc)
        assert(b.toInt == oracles.head(oc), s"DDR output[$oc] mismatch: got=${b.toInt} exp=${oracles.head(oc)}")
      }
    }
  }

  test("TangPrimer20kDdr3SoC(GemmFolded): complete board SoC elaborates cleanly to Verilog") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val (spec, paramsMap, _, _, _, _, _, _) = buildMnistCase(axiCfg, engCfg)

    val report = SpinalConfig(targetDirectory = "out/tmp-folded-soc").generateVerilog(
      new TangPrimer20kDdr3SoC(
        acceleratorFactory = () => new Accelerator(
          dataType = I8(),
          inputShape = Seq(28, 28, 1),
          modelSpec = spec,
          axiConfig = axiCfg,
          engineConfig = engCfg,
          foldedParams = paramsMap
        ),
        axiConfig = axiCfg,
        outCount = 10
      )
    )
    assert(report.toplevelName == "TangPrimer20kDdr3SoC")
  }

  test("Accelerator(GemmFolded): empty foldedParams + runtime shift switch via weights.bin + hasBias=false") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val (spec, paramsMapA, plan, blobA, convW, convB, fcW, fcB) = buildMnistCase(axiCfg, engCfg)
    val paramsMapB = Map(
      0 -> paramsMapA(0).copy(shift = 8),
      4 -> paramsMapA(4).copy(shift = 9)
    )
    val blobB = plan.buildWeightBlob(paramsMapB, axiCfg.dataWidth)

    val rng = new Random(0xA11CE)
    val img = Array.fill(28, 28)(rng.nextInt(16) - 4)
    val rawBytes = (for (y <- 0 until 28; x <- 0 until 28) yield (img(y)(x) & 0xFF).toByte).toArray

    // Elaborate Accelerator with NO foldedParams (all weights/biases/scales/shifts loaded at runtime)
    val compiled = SimConfig.withConfig(SpinalConfig(targetDirectory = "out/tmp-option-a"))
      .compile(new Accelerator(
        dataType = I8(),
        inputShape = Seq(28, 28, 1),
        modelSpec = spec,
        axiConfig = axiCfg,
        engineConfig = engCfg
      ))

    compiled.doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      val memSim = AxiMemorySim(dut.io.axiMaster, dut.clockDomain, AxiMemorySimConfig(maxOutstandingReads = 8))
      memSim.start()

      val imgBase  = 0x10000L
      val wBaseA   = 0x20000L
      val wBaseB   = 0x40000L
      MemoryHarness.writeWords(memSim.memory, imgBase, bytesToWords(rawBytes, 8))
      MemoryHarness.writeWords(memSim.memory, wBaseA, bytesToWords(blobA, 8))
      MemoryHarness.writeWords(memSim.memory, wBaseB, bytesToWords(blobB, 8))

      dut.io.ctrlBus.aw.valid #= false
      dut.io.ctrlBus.w.valid  #= false
      dut.io.ctrlBus.ar.valid #= false
      dut.io.ctrlBus.b.ready  #= false
      dut.io.ctrlBus.r.ready  #= false
      dut.io.outStream.stream.ready #= true
      dut.clockDomain.waitSampling(5)

      def runWithWeights(wBase: Long, exp: Seq[Double]): Unit = {
        StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x08, imgBase)
        StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x0C, wBase)
        StreamingHarness.writeAxiLite(dut.io.ctrlBus, dut.clockDomain)(0x00, 1)
        val got = ArrayBuffer[Int]()
        var cyc = 0
        while (got.length < 10 && cyc < 50000) {
          dut.clockDomain.waitSampling()
          if (dut.io.outStream.stream.valid.toBoolean && dut.io.outStream.stream.ready.toBoolean) {
            got += dut.io.outStream.stream.payload(0).asInstanceOf[SInt].toInt
          }
          cyc += 1
        }
        assert(got.length == 10, s"Timed out waiting for 10 logits at wBase=0x${wBase.toHexString}")
        for (i <- 0 until 10) {
          assert(got(i) == exp(i).toInt, s"wBase=0x${wBase.toHexString} logit[$i]: got=${got(i)} exp=${exp(i).toInt}")
        }
        dut.clockDomain.waitSampling(10)
      }

      runWithWeights(wBaseA, mnistGolden(img, convW, convB, fcW, fcB, shift0 = 9, shift1 = 10))
      runWithWeights(wBaseB, mnistGolden(img, convW, convB, fcW, fcB, shift0 = 8, shift1 = 9))
    }

    // Check explicit hasBias = false prunes PostQuant bias stage even without foldedParams
    val noBiasPlan = FoldedPlanner.plan(
      dataType = I8(),
      inputShape = Seq(8, 8, 1),
      modelSpec = Seq(Conv2D(1, 2, kernelSize = 3, hasBias = false), Flatten(), Linear(72, 4, hasBias = false)),
      paramsByLayer = Map.empty,
      engineCfg = engCfg,
      axiDataWidth = axiCfg.dataWidth
    )
    assert(!noBiasPlan.hwProfile.postQuantCfg.enableBias, "hasBias=false should disable PostQuant bias stage")
  }
}
