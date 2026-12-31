// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import java.nio.charset.StandardCharsets
import java.nio.file.Files
import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.RoundingMode
import spinalML.dtypes.{BF16, FP8_E4M3, I4, I8}
import spinalML.harness.UniversalTestHarness
import spinalML.nn._
import spinalML.utils.MathLUTs

import scala.util.Random

class FoldedMultiTopologyTest extends AnyFunSuite {

  private def refRneShift(x: Long, shift: Int): Long = {
    if (shift <= 0) return x
    if (shift >= 64) return 0L
    val floorDiv = x >> shift
    val rem      = x - (floorDiv << shift)
    val half     = 1L << (shift - 1)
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

  private def encodeBF16(v: Double): Int =
    MathLUTs.floatEncodeFn(8, 7, RoundingMode.Rne)(v).toInt

  private def decodeBF16(bits: Int): Double =
    MathLUTs.floatValFn(8, 7)(bits)

  private def bytesToWords(bytes: Array[Byte], wordBytes: Int): Seq[BigInt] = {
    val nWords = (bytes.length + wordBytes - 1) / wordBytes
    for (w <- 0 until nWords) yield {
      var v = BigInt(0)
      for (b <- 0 until wordBytes) {
        val idx     = w * wordBytes + b
        val byteVal = if (idx < bytes.length) (bytes(idx) & 0xFF) else 0
        v |= (BigInt(byteVal) << (b * 8))
      }
      v
    }
  }

  test("GemmFolded: true SRAM_A spill store + reload on 128-bit AXI4 with residual skip Add") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = 4,
      macK = 4,
      vecLanes = 1,
      tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 1024 // sramAWords=192 (3 tensors); 4 live tensors at Add(0,2) force Node 1 spill + reload at Add(1,3)
    )
    // Node 0: (16, 16) = 64w; h1=L0(x)->64w; h2=L1(h1)->64w;
    // h3 = x + h2 (spills h1); out = h1 + h3 (reloads h1)
    val graph = DagGraph(Seq(16, 16)) { x =>
      val h1 = x.linear(16, customWeightType = Some(I4()))
      val h2 = h1.linear(16, customWeightType = Some(I4()))
      val h3 = x + h2
      h1 + h3
    }
    val rng = new Random(0x31337)
    val w0  = Seq.fill(16 * 16)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(16)(rng.nextInt(11) - 5)
    val m0  = Seq.fill(16)(180)
    val w1  = Seq.fill(16 * 16)(signExtend4(rng.nextInt(16)))
    val b1  = Seq.fill(16)(rng.nextInt(11) - 5)
    val m1  = Seq.fill(16)(160)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 10, isW4 = true),
      1 -> FoldedLayerParams(weightsInt = w1, biasesInt = b1, scaleMuls = m1, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.needSpillDma, "Expected SRAM_A spill to trigger")
    assert(plan.totalSpillBytes > 0, s"Expected positive totalSpillBytes, got ${plan.totalSpillBytes}")
    assert(plan.passes.exists { case DmaSpillPassDesc(true, _, _, _, _) => true; case _ => false }, "Missing spill store pass")
    assert(plan.passes.exists { case DmaSpillPassDesc(false, _, _, _, _) => true; case _ => false }, "Missing spill reload pass")

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))

    val xMat = Array.fill(16, 16)(rng.nextInt(25) - 12)
    def wrapI8(v: Int): Int = ((v << 24) >> 24)
    def runRef(): Seq[Double] = {
      val h1 = Array.ofDim[Int](16, 16)
      for (r <- 0 until 16; c <- 0 until 16) {
        var acc = 0L
        for (k <- 0 until 16) acc += xMat(r)(k).toLong * w0(c * 16 + k).toLong
        h1(r)(c) = clampI8(refRneShift((acc + b0(c)) * m0(c).toLong, 10))
      }
      val h2 = Array.ofDim[Int](16, 16)
      for (r <- 0 until 16; c <- 0 until 16) {
        var acc = 0L
        for (k <- 0 until 16) acc += h1(r)(k).toLong * w1(c * 16 + k).toLong
        h2(r)(c) = clampI8(refRneShift((acc + b1(c)) * m1(c).toLong, 10))
      }
      val out = Array.ofDim[Double](16 * 16)
      for (r <- 0 until 16; c <- 0 until 16) {
        val h3 = wrapI8(xMat(r)(c) + h2(r)(c))
        val h4 = wrapI8(h1(r)(c) + h3)
        out(r * 16 + c) = h4.toDouble
      }
      out.toSeq
    }

    val inBytes = xMat.flatten.map(_.toByte).toArray
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(16, 16), modelGraph = Some(graph),
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(inBytes, 8),
      expectedLogits = Some(runRef()),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded: multi-channel Conv2D (inC=6 > macK, outC=6 > macN) + AvgPool2D + CompactFlatten + Linear (I8)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(inChannels = 6, outChannels = 6, kernelSize = 3, customWeightType = Some(I4())),
      ReLU(),
      AvgPool2D(poolSize = 2, stride = 2),
      Flatten(),
      Linear(inFeatures = 2 * 2 * 6, outFeatures = 6, customWeightType = Some(I4()))
    )
    val rng = new Random(0xC046)
    val cw  = Seq.fill(6 * 3 * 3 * 6)(signExtend4(rng.nextInt(16)))
    val cb  = Seq.fill(6)(rng.nextInt(11) - 5)
    val cm  = Seq.fill(6)(170)
    val fw  = Seq.fill(6 * 24)(signExtend4(rng.nextInt(16)))
    val fb  = Seq.fill(6)(rng.nextInt(11) - 5)
    val fm  = Seq.fill(6)(150)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = cw, biasesInt = cb, scaleMuls = cm, shift = 9, isW4 = true),
      4 -> FoldedLayerParams(weightsInt = fw, biasesInt = fb, scaleMuls = fm, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(6, 6, 6), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.needPool2d && plan.hwProfile.needCompact)

    val img  = Array.fill(6, 6, 6)(rng.nextInt(11) - 5)
    val conv = Array.ofDim[Int](4, 4, 6)
    for (yo <- 0 until 4; xo <- 0 until 4; oc <- 0 until 6) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 6) {
        acc += img(yo + ky)(xo + kx)(ic).toLong * cw(oc * 54 + (ky * 3 + kx) * 6 + ic).toLong
      }
      val q = clampI8(refRneShift((acc + cb(oc)) * cm(oc).toLong, 9))
      conv(yo)(xo)(oc) = scala.math.max(0, q)
    }

    val flat = new Array[Int](24)
    for (yo <- 0 until 2; xo <- 0 until 2; c <- 0 until 6) {
      val sum = conv(2 * yo)(2 * xo)(c) + conv(2 * yo)(2 * xo + 1)(c) +
        conv(2 * yo + 1)(2 * xo)(c) + conv(2 * yo + 1)(2 * xo + 1)(c)
      flat((yo * 2 + xo) * 6 + c) = refRneShift(sum.toLong, 2).toInt
    }

    val golden = for (oc <- 0 until 6) yield {
      var acc = 0L
      for (k <- 0 until 24) acc += flat(k).toLong * fw(oc * 24 + k).toLong
      clampI8(refRneShift((acc + fb(oc)) * fm(oc).toLong, 10)).toDouble
    }

    val blob     = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val inBytes  = (for (y <- 0 until 6; x <- 0 until 6; c <- 0 until 6) yield img(y)(x)(c).toByte).toArray
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(6, 6, 6), modelSpec = spec,
        axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(inBytes, 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded(BF16): Conv2D(1x1) -> LayerNorm1D -> Linear -> Softmax executes end-to-end") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kFast // macN=4, macK=8, vecLanes=2
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(inChannels = 4, outChannels = 4, kernelSize = 1),
      LayerNorm1D(features = 4),
      Linear(inFeatures = 4, outFeatures = 4),
      Softmax()
    )
    val rng = new Random(0xBF16)
    val cw  = Seq.fill(4 * 4)((rng.nextDouble() - 0.5) * 0.5)
    val cb  = Seq.fill(4)(0.1)
    val lw  = Seq.fill(4 * 4)((rng.nextDouble() - 0.5) * 0.5)
    val lb  = Seq.fill(4)(0.05)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsDouble = cw, biasesDouble = cb),
      1 -> FoldedLayerParams(gammaDouble = Seq.fill(4)(1.0), betaDouble = Seq.fill(4)(0.0)),
      2 -> FoldedLayerParams(weightsDouble = lw, biasesDouble = lb)
    )
    val plan   = FoldedPlanner.plan(BF16(), Seq(2, 2, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    val blob   = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val ramMem = new Array[Byte](1 << 18)
    Array.copy(blob, 0, ramMem, 0x10000, blob.length)

    // Dense [2, 2, 4] BF16 input at 0x00000 (4 channels % macK=8 != 0 -> unpacked densely by stateLoadInput)
    for (p <- 0 until 4; c <- 0 until 4) {
      val b   = encodeBF16((p + 1) * 0.25 + c * 0.1)
      val off = (p * 4 + c) * 2
      ramMem(off)     = (b & 0xFF).toByte
      ramMem(off + 1) = ((b >> 8) & 0xFF).toByte
    }

    SimConfig.compile(GemmFoldedEngine(BF16(), BF16(), plan, axiCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimAxiRam.attach(dut.io.axiMaster, dut.clockDomain, ramMem, 128)
      dut.io.start #= false; dut.io.writeToDdr #= true; dut.io.loadFromDdr #= true
      dut.io.inputDdrAddr #= 0x00000L; dut.io.weightDdrAddr #= 0x10000L; dut.io.outputDdrAddr #= 0x30000L
      dut.io.inStream.valid #= false; dut.io.outStream.ready #= true
      dut.clockDomain.waitSampling(3)

      dut.io.start #= true; dut.clockDomain.waitSampling(); dut.io.start #= false
      var cyc = 0
      while (!dut.io.done.toBoolean && cyc < 50000) { dut.clockDomain.waitSampling(); cyc += 1 }
      assert(dut.io.done.toBoolean, "BF16 Conv->LayerNorm->Linear->Softmax timed out")

      // Softmax over 4 output classes for each pixel: sum(row) ~= 1.0, all probabilities in [0, 1]
      for (p <- 0 until 4) {
        var rowSum = 0.0
        for (c <- 0 until 4) {
          val off  = 0x30000 + (p * 16 + c * 2)
          val bits = (ramMem(off) & 0xFF) | ((ramMem(off + 1) & 0xFF) << 8)
          val prob = decodeBF16(bits)
          assert(prob >= 0.0 && prob <= 1.01, s"Invalid softmax prob at ($p,$c): $prob")
          rowSum += prob
        }
        assert(scala.math.abs(rowSum - 1.0) < 0.08, s"Softmax row $p sum=$rowSum expected ~1.0")
      }
    }
  }

  test("GemmFolded(I8): non-pow2 AvgPool2D(3x3) + CompactFlatten + Linear matches bit-exact") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val spec: Seq[LayerSpec] = Seq(
      AvgPool2D(poolSize = 3, stride = 1),
      Flatten(),
      Linear(inFeatures = 2 * 2 * 6, outFeatures = 4, customWeightType = Some(I4()))
    )
    val rng = new Random(0xA933)
    val fw  = Seq.fill(4 * 24)(signExtend4(rng.nextInt(16)))
    val fb  = Seq.fill(4)(rng.nextInt(11) - 5)
    val fm  = Seq.fill(4)(150)
    val paramsMap = Map(
      2 -> FoldedLayerParams(weightsInt = fw, biasesInt = fb, scaleMuls = fm, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(4, 4, 6), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.vecCfg.enableNonPow2Avg, "Expected enableNonPow2Avg for 3x3 AvgPool2D")

    val img = Array.fill(4, 4, 6)(rng.nextInt(21) - 10)
    val rec = spinalML.ops.RequantizeMath.reciprocalParams(9, (BigInt(1) << 8) * 9, engCfg.rounding)
    val flat = new Array[Int](24)
    for (yo <- 0 until 2; xo <- 0 until 2; c <- 0 until 6) {
      var sum = 0L
      for (ky <- 0 until 3; kx <- 0 until 3) sum += img(yo + ky)(xo + kx)(c).toLong
      flat((yo * 2 + xo) * 6 + c) = clampI8(refRneShift(sum * rec.mul.toLong, rec.shift))
    }
    val golden = for (oc <- 0 until 4) yield {
      var acc = 0L
      for (k <- 0 until 24) acc += flat(k).toLong * fw(oc * 24 + k).toLong
      clampI8(refRneShift((acc + fb(oc)) * fm(oc).toLong, 10)).toDouble
    }

    val blob     = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val inBytes  = (for (y <- 0 until 4; x <- 0 until 4; c <- 0 until 6) yield img(y)(x)(c).toByte).toArray
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(4, 4, 6), modelSpec = spec,
        axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(inBytes, 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded(BF16): non-pow2 LayerNorm1D(features=6) executes end-to-end with zero mean") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kFast // macN=4, macK=8, vecLanes=2
    val spec: Seq[LayerSpec] = Seq(
      LayerNorm1D(features = 6)
    )
    val paramsMap = Map(
      0 -> FoldedLayerParams(gammaDouble = Seq.fill(6)(1.0), betaDouble = Seq.fill(6)(0.0))
    )
    val plan = FoldedPlanner.plan(BF16(), Seq(2, 6), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.vecCfg.enableNonPow2Avg, "Expected enableNonPow2Avg for LayerNorm1D(6)")
    val blob   = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val ramMem = new Array[Byte](1 << 18)
    Array.copy(blob, 0, ramMem, 0x10000, blob.length)

    // Two rows of 6 BF16 values (macK=8 -> padded to 1 word per row? 6 < 8 so dense input unpacks!)
    val rows = Seq(
      Seq(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
      Seq(-3.0, -1.0, 0.0, 1.0, 2.0, 7.0)
    )
    for (r <- rows.indices; c <- 0 until 6) {
      val b   = encodeBF16(rows(r)(c))
      val off = (r * 6 + c) * 2
      ramMem(off)     = (b & 0xFF).toByte
      ramMem(off + 1) = ((b >> 8) & 0xFF).toByte
    }

    SimConfig.compile(GemmFoldedEngine(BF16(), BF16(), plan, axiCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimAxiRam.attach(dut.io.axiMaster, dut.clockDomain, ramMem, 128)
      dut.io.start #= false; dut.io.writeToDdr #= true; dut.io.loadFromDdr #= true
      dut.io.inputDdrAddr #= 0x00000L; dut.io.weightDdrAddr #= 0x10000L; dut.io.outputDdrAddr #= 0x30000L
      dut.io.inStream.valid #= false; dut.io.outStream.ready #= true
      dut.clockDomain.waitSampling(3)

      dut.io.start #= true; dut.clockDomain.waitSampling(); dut.io.start #= false
      var cyc = 0
      while (!dut.io.done.toBoolean && cyc < 50000) { dut.clockDomain.waitSampling(); cyc += 1 }
      assert(dut.io.done.toBoolean, "BF16 LayerNorm1D(6) timed out")

      for (r <- rows.indices) {
        val outRow = (0 until 6).map { c =>
          val off  = 0x30000 + (r * 16 + c * 2)
          val bits = (ramMem(off) & 0xFF) | ((ramMem(off + 1) & 0xFF) << 8)
          decodeBF16(bits)
        }
        val mean = outRow.sum / 6.0
        val varV = outRow.map(v => (v - mean) * (v - mean)).sum / 6.0
        assert(scala.math.abs(mean) < 0.08, s"LayerNorm(6) row $r mean=$mean expected ~0.0 (out=$outRow)")
        assert(scala.math.abs(varV - 1.0) < 0.15, s"LayerNorm(6) row $r var=$varV expected ~1.0 (out=$outRow)")
      }
    }
  }

  test("GemmFolded(I8): strided Conv2D(stride=2, pad=1) and Conv1D(stride=2) bit-exact") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact

    // A) Conv2D: 6x6x4, k=3, pad=1, stride=2 -> 3x3x4
    val spec2d: Seq[LayerSpec] = Seq(
      Conv2D(inChannels = 4, outChannels = 4, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, stride = 2, customWeightType = Some(I4()))
    )
    val rng = new Random(0x5721D)
    val cw  = Seq.fill(4 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val cb  = Seq.fill(4)(rng.nextInt(11) - 5)
    val cm  = Seq.fill(4)(160)
    val p2d = Map(0 -> FoldedLayerParams(weightsInt = cw, biasesInt = cb, scaleMuls = cm, shift = 9, isW4 = true))
    val plan2d = FoldedPlanner.plan(I8(), Seq(6, 6, 4), spec2d, p2d, engCfg, axiCfg.dataWidth)
    assert(plan2d.outputShape == Seq(3, 3, 4))

    val img = Array.fill(6, 6, 4)(rng.nextInt(15) - 7)
    val golden2d = for (yo <- 0 until 3; xo <- 0 until 3; oc <- 0 until 4) yield {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3) {
        val iy = yo * 2 - 1 + ky
        val ix = xo * 2 - 1 + kx
        if (iy >= 0 && iy < 6 && ix >= 0 && ix < 6) {
          for (ic <- 0 until 4) acc += img(iy)(ix)(ic).toLong * cw(oc * 36 + (ky * 3 + kx) * 4 + ic).toLong
        }
      }
      clampI8(refRneShift((acc + cb(oc)) * cm(oc).toLong, 9)).toDouble
    }
    val compiled2d = SimConfig.compile(new Accelerator(dataType = I8(), inputShape = Seq(6, 6, 4), modelSpec = spec2d, axiConfig = axiCfg, engineConfig = engCfg, foldedParams = p2d))
    UniversalTestHarness.run(
      compiled = compiled2d,
      weightsWords = bytesToWords(plan2d.buildWeightBlob(p2d, axiCfg.dataWidth), 8),
      imageWords = bytesToWords((for (y <- 0 until 6; x <- 0 until 6; c <- 0 until 4) yield img(y)(x)(c).toByte).toArray, 8),
      expectedLogits = Some(golden2d),
      imgBase = 0x10000L, weightBase = 0x20000L, timeoutCycles = 80000
    )

    // B) Conv1D: 9x4, k=3, stride=2 -> 4x4
    val spec1d: Seq[LayerSpec] = Seq(
      Conv1D(inChannels = 4, outChannels = 4, kernelSize = 3, stride = 2, customWeightType = Some(I4()))
    )
    val w1 = Seq.fill(4 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b1 = Seq.fill(4)(rng.nextInt(9) - 4)
    val m1 = Seq.fill(4)(150)
    val p1d = Map(0 -> FoldedLayerParams(weightsInt = w1, biasesInt = b1, scaleMuls = m1, shift = 9, isW4 = true))
    val plan1d = FoldedPlanner.plan(I8(), Seq(9, 4), spec1d, p1d, engCfg, axiCfg.dataWidth)
    assert(plan1d.outputShape == Seq(4, 4))

    val sig = Array.fill(9, 4)(rng.nextInt(15) - 7)
    val golden1d = for (pos <- 0 until 4; oc <- 0 until 4) yield {
      var acc = 0L
      for (kk <- 0 until 3; ic <- 0 until 4) acc += sig(pos * 2 + kk)(ic).toLong * w1(oc * 12 + kk * 4 + ic).toLong
      clampI8(refRneShift((acc + b1(oc)) * m1(oc).toLong, 9)).toDouble
    }
    val compiled1d = SimConfig.compile(new Accelerator(dataType = I8(), inputShape = Seq(9, 4), modelSpec = spec1d, axiConfig = axiCfg, engineConfig = engCfg, foldedParams = p1d))
    UniversalTestHarness.run(
      compiled = compiled1d,
      weightsWords = bytesToWords(plan1d.buildWeightBlob(p1d, axiCfg.dataWidth), 8),
      imageWords = bytesToWords((for (l <- 0 until 9; c <- 0 until 4) yield sig(l)(c).toByte).toArray, 8),
      expectedLogits = Some(golden1d),
      imgBase = 0x10000L, weightBase = 0x20000L, timeoutCycles = 80000
    )
  }

  test("RuntimeArtifact: exports clean config.json and model.bin for both GemmFolded and Dataflow") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val tmpDir = Files.createTempDirectory("spinalml-artifact-test")
    try {
      // 1. GemmFolded bundle
      val foldedSpec = Seq(Conv2D(1, 2, 5, customWeightType = Some(I4())), ReLU(), Flatten(), Linear(2 * 2 * 2, 4, customWeightType = Some(I4())))
      val fParams = Map(
        0 -> FoldedLayerParams(weightsInt = Seq.fill(50)(1), biasesInt = Seq(0, 0), scaleMuls = Seq(512, 512), shift = 9, isW4 = true),
        3 -> FoldedLayerParams(weightsInt = Seq.fill(32)(1), biasesInt = Seq.fill(4)(0), scaleMuls = Seq.fill(4)(1024), shift = 10, isW4 = true)
      )
      var foldedAcc: Accelerator[SInt] = null
      SpinalConfig(targetDirectory = "out/tmp-artifact-folded").generateVerilog {
        foldedAcc = new Accelerator(
          dataType = I8(), inputShape = Seq(6, 6, 1), modelSpec = foldedSpec,
          axiConfig = axiCfg, engineConfig = EngineConfig.GemmFolded.tang20kCompact, foldedParams = fParams
        )
        foldedAcc
      }
      val foldedDir = tmpDir.resolve("folded")
      val cfgPath   = RuntimeArtifact.exportFoldedBundle(foldedDir, "tiny_cnn", foldedAcc, fParams, outputScale = 0.25)
      val cfgStr    = new String(Files.readAllBytes(cfgPath), StandardCharsets.UTF_8)
      val wBytes    = Files.readAllBytes(foldedDir.resolve("model.bin"))
      assert(cfgStr.contains(""""format": "spinalml/v1""""))
      assert(cfgStr.contains(""""engine": "gemm_folded""""))
      assert(cfgStr.contains(""""bitstream": "tiny_cnn.fs""""))
      assert(cfgStr.contains(""""model": "model.bin""""))
      assert(cfgStr.contains(""""instr_offset_bytes":"""))
      assert(cfgStr.contains(""""instr_bytes":"""))
      assert(cfgStr.contains(""""scale": 0.25"""))
      assert(cfgStr.contains(""""dequant_scale_0x30": null"""))
      assert(wBytes.length == foldedAcc.foldedBackend.plan.totalBlobBytes)

      // 2. Dataflow bundle
      val dfSpec = Seq(Conv2D(1, 2, 5, customWeightType = Some(I4())), Cast(FP8_E4M3(), runtimeScale = true, scales = Seq(0.08544922)), Flatten(), Linear(8, 4))
      var dfAcc: Accelerator[SInt] = null
      SpinalConfig(targetDirectory = "out/tmp-artifact-df").generateVerilog {
        dfAcc = new Accelerator(dataType = I8(), inputShape = Seq(6, 6, 1), modelSpec = dfSpec, axiConfig = axiCfg)
        dfAcc
      }
      val dfDir  = tmpDir.resolve("dataflow")
      val dfPath = RuntimeArtifact.writeBundle(dfDir, RuntimeArtifact.fromAccelerator("tiny_df", dfAcc), None)
      val dfStr  = new String(Files.readAllBytes(dfPath), StandardCharsets.UTF_8)
      assert(dfStr.contains(""""engine": "dataflow""""))
      assert(dfStr.contains(""""output": {""") && dfStr.contains(""""dtype": "FP8_E4M3""""))
      assert(!dfStr.contains(""""dequant_scale_0x30": null"""))
    } finally {
      def rm(p: java.nio.file.Path): Unit = {
        if (Files.isDirectory(p)) Files.list(p).forEach(rm)
        Files.deleteIfExists(p)
      }
      rm(tmpDir)
    }
  }

  test("GemmFolded: diverging multi-branch DagGraph (shared Linear feeding ReLU and Linear without unsound ReLU fusion)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    // Layer 0 (node 1): h = x.linear(8) — shared by ReLU (layer 1) AND Linear (layer 2).
    // ReLU must NOT fuse into layer 0 because layer 2 needs un-ReLU'd negative values from h.
    val graph = DagGraph(Seq(4, 8)) { x =>
      val h  = x.linear(8)
      val b1 = h.relu()
      val b2 = h.linear(8)
      b1 + b2
    }
    val rng = new Random(0xDA601)
    val w0  = Seq.fill(8 * 8)(rng.nextInt(15) - 7)
    val b0  = Seq.fill(8)(rng.nextInt(11) - 5)
    val m0  = Seq.fill(8)(120)
    val w2  = Seq.fill(8 * 8)(rng.nextInt(15) - 7)
    val b2  = Seq.fill(8)(rng.nextInt(11) - 5)
    val m2  = Seq.fill(8)(120)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9),
      2 -> FoldedLayerParams(weightsInt = w2, biasesInt = b2, scaleMuls = m2, shift = 9)
    )
    val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val xMat = Array.fill(4, 8)(rng.nextInt(25) - 12)
    def wrapI8(v: Int): Int = ((v << 24) >> 24)
    val h = Array.ofDim[Int](4, 8)
    for (r <- 0 until 4; c <- 0 until 8) {
      var acc = 0L
      for (k <- 0 until 8) acc += xMat(r)(k).toLong * w0(c * 8 + k).toLong
      h(r)(c) = clampI8(refRneShift((acc + b0(c)) * m0(c).toLong, 9))
    }
    assert(h.flatten.exists(_ < 0), "Test requires negative values in shared node h to catch unsound ReLU fusion")

    val golden = for (r <- 0 until 4; c <- 0 until 8) yield {
      val reluH = scala.math.max(0, h(r)(c))
      var acc = 0L
      for (k <- 0 until 8) acc += h(r)(k).toLong * w2(c * 8 + k).toLong
      val linH = clampI8(refRneShift((acc + b2(c)) * m2(c).toLong, 9))
      wrapI8(reluH + linH).toDouble
    }

    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = graph.inputShape, modelGraph = Some(graph),
        axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(xMat.flatten.map(_.toByte).toArray, 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded: Concat(axis=0) merges two parallel Linear branches bit-exact (I8)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val graph = DagGraph(Seq(3, 8)) { x =>
      val a = x.linear(8)
      val b = x.linear(8)
      a.concat(b, axis = 0)
    }
    val rng = new Random(0xCA700)
    val wa = Seq.fill(8 * 8)(rng.nextInt(15) - 7)
    val ba = Seq.fill(8)(rng.nextInt(11) - 5)
    val wb = Seq.fill(8 * 8)(rng.nextInt(15) - 7)
    val bb = Seq.fill(8)(rng.nextInt(11) - 5)
    val m  = Seq.fill(8)(120)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = wa, biasesInt = ba, scaleMuls = m, shift = 9),
      1 -> FoldedLayerParams(weightsInt = wb, biasesInt = bb, scaleMuls = m, shift = 9)
    )
    val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val xMat = Array.fill(3, 8)(rng.nextInt(25) - 12)
    def runLin(w: Seq[Int], b: Seq[Int]): Seq[Double] = {
      for (r <- 0 until 3; c <- 0 until 8) yield {
        var acc = 0L
        for (k <- 0 until 8) acc += xMat(r)(k).toLong * w(c * 8 + k).toLong
        clampI8(refRneShift((acc + b(c)) * m(c).toLong, 9)).toDouble
      }
    }
    val golden = runLin(wa, ba) ++ runLin(wb, bb)

    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = graph.inputShape, modelGraph = Some(graph),
        axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(xMat.flatten.map(_.toByte).toArray, 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded: Concat(axis=-1) interleaves unaligned NHWC channels (3 + 5 = 8 on macK=4) bit-exact (I8)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact
    val graph = DagGraph(Seq(4, 4, 3)) { x =>
      val a = x.conv2d(outChannels = 3, kernelSize = 3)
      val b = x.conv2d(outChannels = 5, kernelSize = 3)
      a.concat(b, axis = -1)
    }
    val rng = new Random(0xCA7C4)
    val wa = Seq.fill(3 * 9 * 3)(rng.nextInt(15) - 7)
    val ba = Seq.fill(3)(rng.nextInt(11) - 5)
    val ma = Seq.fill(3)(110)
    val wb = Seq.fill(5 * 9 * 3)(rng.nextInt(15) - 7)
    val bb = Seq.fill(5)(rng.nextInt(11) - 5)
    val mb = Seq.fill(5)(110)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = wa, biasesInt = ba, scaleMuls = ma, shift = 9),
      1 -> FoldedLayerParams(weightsInt = wb, biasesInt = bb, scaleMuls = mb, shift = 9)
    )
    val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val img = Array.fill(4, 4, 3)(rng.nextInt(25) - 12)
    def runConv(outC: Int, w: Seq[Int], b: Seq[Int], m: Seq[Int]): Array[Array[Array[Int]]] = {
      val out = Array.ofDim[Int](2, 2, outC)
      for (y <- 0 until 2; x <- 0 until 2; oc <- 0 until outC) {
        var acc = 0L
        for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 3) {
          acc += img(y + ky)(x + kx)(ic).toLong * w(oc * 27 + (ky * 3 + kx) * 3 + ic).toLong
        }
        out(y)(x)(oc) = clampI8(refRneShift((acc + b(oc)) * m(oc).toLong, 9))
      }
      out
    }
    val ca = runConv(3, wa, ba, ma)
    val cb = runConv(5, wb, bb, mb)
    val golden = for (y <- 0 until 2; x <- 0 until 2; c <- 0 until 8) yield {
      if (c < 3) ca(y)(x)(c).toDouble else cb(y)(x)(c - 3).toDouble
    }

    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = graph.inputShape, modelGraph = Some(graph),
        axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords((for (y <- 0 until 4; x <- 0 until 4; c <- 0 until 3) yield img(y)(x)(c).toByte).toArray, 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 80000
    )
  }

  test("GemmFolded: Conv2D symmetric padding=2 (5x5 SAME) and asymmetric pads=(1,1,2,2) bit-exact (I8)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded.tang20kCompact

    def runPaddedCase(kSize: Int, outC: Int, pTop: Int, pLeft: Int, pBot: Int, pRight: Int, seed: Long): Unit = {
      val hIn = 4; val wIn = 4; val inC = 2
      val hOut = hIn + pTop + pBot - kSize + 1
      val wOut = wIn + pLeft + pRight - kSize + 1
      val graph = DagGraph(Seq(hIn, wIn, inC)) { x =>
        if (pTop == pLeft && pLeft == pBot && pBot == pRight)
          x.conv2d(outChannels = outC, kernelSize = kSize, padding = pTop)
        else
          x.conv2d(outChannels = outC, kernelSize = kSize, pads = Some((pTop, pLeft, pBot, pRight)))
      }
      val rng = new Random(seed)
      val w = Seq.fill(outC * kSize * kSize * inC)(rng.nextInt(11) - 5)
      val b = Seq.fill(outC)(rng.nextInt(9) - 4)
      val m = Seq.fill(outC)(110)
      val paramsMap = Map(0 -> FoldedLayerParams(weightsInt = w, biasesInt = b, scaleMuls = m, shift = 9))
      val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
      val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

      val img = Array.fill(hIn, wIn, inC)(rng.nextInt(21) - 10)
      val outLanesAligned = ((outC + engCfg.macK - 1) / engCfg.macK) * engCfg.macK
      val golden = for (yo <- 0 until hOut; xo <- 0 until wOut; oc <- 0 until outLanesAligned) yield {
        if (oc < outC) {
          var acc = 0L
          for (ky <- 0 until kSize; kx <- 0 until kSize; ic <- 0 until inC) {
            val iy = yo + ky - pTop
            val ix = xo + kx - pLeft
            if (iy >= 0 && iy < hIn && ix >= 0 && ix < wIn) {
              acc += img(iy)(ix)(ic).toLong * w(oc * kSize * kSize * inC + (ky * kSize + kx) * inC + ic).toLong
            }
          }
          clampI8(refRneShift((acc + b(oc)) * m(oc).toLong, 9)).toDouble
        } else {
          0.0
        }
      }
      val compiled = SimConfig.compile(
        new Accelerator(
          dataType = I8(), inputShape = graph.inputShape, modelGraph = Some(graph),
          axiConfig = axiCfg, engineConfig = engCfg, foldedParams = paramsMap
        )
      )
      UniversalTestHarness.run(
        compiled = compiled,
        weightsWords = bytesToWords(blob, 8),
        imageWords = bytesToWords((for (y <- 0 until hIn; x <- 0 until wIn; c <- 0 until inC) yield img(y)(x)(c).toByte).toArray, 8),
        expectedLogits = Some(golden),
        imgBase = 0x10000L,
        weightBase = 0x20000L,
        timeoutCycles = 80000
      )
    }

    runPaddedCase(kSize = 5, outC = 3, pTop = 2, pLeft = 2, pBot = 2, pRight = 2, seed = 0x5A3E5)
    runPaddedCase(kSize = 4, outC = 2, pTop = 1, pLeft = 1, pBot = 2, pRight = 2, seed = 0xA51F4)
  }
}
