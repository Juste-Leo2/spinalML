// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core.sim._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.RoundingMode
import spinalML.dtypes.{I4, I8}
import spinalML.harness.UniversalTestHarness
import spinalML.nn._

import scala.util.Random

class FoldedSpatialTilingTest extends AnyFunSuite {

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
    math.max(-128L, math.min(127L, x)).toInt

  private def signExtend4(v: Int): Int = {
    val n = v & 0xF
    if ((n & 0x8) != 0) n - 16 else n
  }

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

  private def assertPassesInBounds(plan: FoldedPlan): Unit = {
    val lim = plan.hwProfile.sramAWords
    for (p <- plan.passes) p match {
      case g: GemmPassDesc =>
        val inEnd  = g.aBaseWord + g.hIn * g.wordsPerRow
        val outEnd = g.dstBaseWord + g.mTot * g.dstRowStrideWords
        assert(g.aBaseWord >= 0 && inEnd <= lim, s"GEMM input out of bounds [$g.aBaseWord..$inEnd) > $lim")
        assert(g.dstBaseWord >= 0 && outEnd <= lim, s"GEMM output out of bounds [${g.dstBaseWord}..$outEnd) > $lim")
        assert(outEnd <= g.aBaseWord || inEnd <= g.dstBaseWord, s"GEMM input/output overlap on layer ${g.srcLayerIdx}")
      case mp: Pool2dPassDesc =>
        val inEnd  = mp.srcBaseWord + mp.hIn * mp.wIn * mp.cChunks
        val outEnd = mp.dstBaseWord + mp.hOut * mp.wOut * mp.cChunks
        assert(mp.srcBaseWord >= 0 && inEnd <= lim, s"Pool input out of bounds > $lim")
        assert(mp.dstBaseWord >= 0 && outEnd <= lim, s"Pool output out of bounds > $lim")
        assert(outEnd <= mp.srcBaseWord || inEnd <= mp.dstBaseWord, "Pool input/output overlap")
      case sp: DmaSpillPassDesc =>
        assert(sp.sramBaseWord >= 0 && sp.sramBaseWord + sp.numWords <= lim, s"DMA spill out of bounds > $lim")
      case _ =>
    }
  }

  private def conv2dReluRef(
    x: Array[Int], h: Int, w: Int, inC: Int, outC: Int, k: Int, pad: Int,
    weights: Seq[Int], biases: Seq[Int], muls: Seq[Int], shift: Int
  ): Array[Int] = {
    val out = new Array[Int](h * w * outC)
    for (yo <- 0 until h; xo <- 0 until w; oc <- 0 until outC) {
      var acc = 0L
      for (ky <- 0 until k; kx <- 0 until k; ic <- 0 until inC) {
        val yi = yo + ky - pad
        val xi = xo + kx - pad
        val xv = if (yi >= 0 && yi < h && xi >= 0 && xi < w) x((yi * w + xi) * inC + ic) else 0
        val wv = weights(oc * k * k * inC + (ky * k + kx) * inC + ic)
        acc += xv.toLong * wv.toLong
      }
      val q = clampI8(refRneShift((acc + biases(oc)) * muls(oc).toLong, shift))
      out((yo * w + xo) * outC + oc) = math.max(0, q)
    }
    out
  }

  private def maxPool2dRef(x: Array[Int], h: Int, w: Int, c: Int, k: Int, stride: Int): Array[Int] = {
    val ho = (h - k) / stride + 1
    val wo = (w - k) / stride + 1
    val out = new Array[Int](ho * wo * c)
    for (yo <- 0 until ho; xo <- 0 until wo; ch <- 0 until c) {
      var best = Int.MinValue
      for (ky <- 0 until k; kx <- 0 until k) {
        val v = x(((yo * stride + ky) * w + (xo * stride + kx)) * c + ch)
        if (v > best) best = v
      }
      out((yo * wo + xo) * c + ch) = best
    }
    out
  }

  private def linearRef(
    x: Array[Int], inF: Int, outF: Int,
    weights: Seq[Int], biases: Seq[Int], muls: Seq[Int], shift: Int
  ): Array[Int] = {
    val out = new Array[Int](outF)
    for (oc <- 0 until outF) {
      var acc = 0L
      for (ic <- 0 until inF) acc += x(ic).toLong * weights(oc * inF + ic).toLong
      out(oc) = clampI8(refRneShift((acc + biases(oc)) * muls(oc).toLong, shift))
    }
    out
  }

  test("Spatial tiling keeps sramAWords bounded at 4096 for 64x64 (1->16->32) and 128x128x4") {
    val cfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 24576, spatialTiling = true
    )
    val rpsBigSpec: Seq[LayerSpec] = Seq(
      Conv2D(1, 16, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(2, 2),
      Conv2D(16, 32, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(2, 2),
      Flatten(),
      Linear(16 * 16 * 32, 8, customWeightType = Some(I8()))
    )
    val plan64 = FoldedPlanner.plan(I8(), Seq(64, 64, 1), rpsBigSpec, Map.empty, cfg, 128)
    assert(plan64.hwProfile.sramAWords == 4096, s"Expected 4096w bounded sramA, got ${plan64.hwProfile.sramAWords}")
    assert(!plan64.inputInDdr)
    assert(plan64.totalSpillBytes > 0)
    assertPassesInBounds(plan64)

    val uniqueOffsetsL0 = plan64.passes.collect { case g: GemmPassDesc if g.srcLayerIdx == 0 => g.wDdrOffsetBytes }.distinct
    val totalBandsL0    = plan64.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false }
    assert(totalBandsL0 >= 4, s"Expected multi-band tiling on layer 0, got $totalBandsL0")
    assert(uniqueOffsetsL0.length <= 2, s"Expected deduplicated weight offsets across bands, got ${uniqueOffsetsL0.length}")

    val big128Spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 16, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      Flatten(),
      Linear(8 * 8 * 16, 8, customWeightType = Some(I8()))
    )
    val plan128 = FoldedPlanner.plan(I8(), Seq(128, 128, 4), big128Spec, Map.empty, cfg, 128)
    assert(plan128.hwProfile.sramAWords == 4096, s"Expected 4096w bounded sramA for 128x128x4, got ${plan128.hwProfile.sramAWords}")
    assert(plan128.inputInDdr, "Expected 128x128x4 input to stream directly from inputDdrAddr")
    assertPassesInBounds(plan128)
  }

  test("Spatial tiling Verilator bit-exact: multi-band Conv2D+ReLU+MaxPool2D+Conv2D+Linear with nTot>maxTileN and remainder band") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1920, // sramAWords = 320w -> Conv2D(4->16) uses 6 bands (3,3,3,3,3,1)
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 16, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2), // 8x8x16 = 256w
      Conv2D(16, 16, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      Flatten(),
      Linear(8 * 8 * 16, 8, customWeightType = Some(I4()))
    )
    val rng = new Random(0x51A7)
    val w0  = Seq.fill(16 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(16)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(16)(170)
    val w3  = Seq.fill(16 * 3 * 3 * 16)(signExtend4(rng.nextInt(16)))
    val b3  = Seq.fill(16)(rng.nextInt(9) - 4)
    val m3  = Seq.fill(16)(140)
    val w6  = Seq.fill(8 * 1024)(signExtend4(rng.nextInt(16)))
    val b6  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m6  = Seq.fill(8)(120)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true),
      3 -> FoldedLayerParams(weightsInt = w3, biasesInt = b3, scaleMuls = m3, shift = 10, isW4 = true),
      6 -> FoldedLayerParams(weightsInt = w6, biasesInt = b6, scaleMuls = m6, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(16, 16, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.sramAWords == 320)
    assert(plan.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false } == 6)
    assertPassesInBounds(plan)

    val x = Array.fill(16 * 16 * 4)(rng.nextInt(17) - 8)
    val y0 = conv2dReluRef(x, 16, 16, 4, 16, 3, 1, w0, b0, m0, 9)
    val y2 = maxPool2dRef(y0, 16, 16, 16, 2, 2)
    val y3 = conv2dReluRef(y2, 8, 8, 16, 16, 3, 1, w3, b3, m3, 10)
    val y6 = linearRef(y3, 1024, 8, w6, b6, m6, 10).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(16, 16, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(y6),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 250000
    )
  }

  test("Spatial tiling Verilator bit-exact: inputInDdr streams Layer 0 bands directly from inputDdrAddr") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1200, // sramAWords = 200w < 256w inputWords -> inputInDdr = true
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2), // 8x8x8 = 128w
      Flatten(),
      Linear(8 * 8 * 8, 4, customWeightType = Some(I4()))
    )
    val rng = new Random(0x1DD8)
    val w0  = Seq.fill(8 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(8)(160)
    val w4  = Seq.fill(4 * 512)(signExtend4(rng.nextInt(16)))
    val b4  = Seq.fill(4)(rng.nextInt(9) - 4)
    val m4  = Seq.fill(4)(130)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true),
      4 -> FoldedLayerParams(weightsInt = w4, biasesInt = b4, scaleMuls = m4, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(16, 16, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.inputInDdr, "Expected inputInDdr=true when inputWords > sramAWords")
    assert(plan.hwProfile.sramAWords == 200)
    assertPassesInBounds(plan)

    val x  = Array.fill(16 * 16 * 4)(rng.nextInt(17) - 8)
    val y0 = conv2dReluRef(x, 16, 16, 4, 8, 3, 1, w0, b0, m0, 9)
    val y2 = maxPool2dRef(y0, 16, 16, 8, 2, 2)
    val y4 = linearRef(y2, 512, 4, w4, b4, m4, 10).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(16, 16, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(y4),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 200000
    )
  }

  test("Spatial tiling keeps sramAWords bounded at 4096 for 224x224x4 and unaligned 53x47x4") {
    val cfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 24576, spatialTiling = true
    )
    val spec224: Seq[LayerSpec] = Seq(
      Conv2D(4, 16, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, stride = 2, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      Flatten(),
      Linear(7 * 7 * 16, 8, customWeightType = Some(I8()))
    )
    val plan224 = FoldedPlanner.plan(I8(), Seq(224, 224, 4), spec224, Map.empty, cfg, 128)
    assert(plan224.hwProfile.sramAWords == 4096, s"Expected 4096w for 224x224x4, got ${plan224.hwProfile.sramAWords}")
    assert(plan224.inputInDdr)
    assertPassesInBounds(plan224)

    val spec53: Seq[LayerSpec] = Seq(
      Conv2D(4, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      MaxPool2D(2, 2),
      Flatten(),
      Linear(6 * 5 * 8, 8, customWeightType = Some(I8()))
    )
    val plan53 = FoldedPlanner.plan(I8(), Seq(53, 47, 4), spec53, Map.empty, cfg, 128)
    assert(plan53.hwProfile.sramAWords == 4096, s"Expected 4096w for unaligned 53x47x4, got ${plan53.hwProfile.sramAWords}")
    assert(plan53.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false } >= 2)
    assertPassesInBounds(plan53)
  }

  test("Spatial tiling Verilator bit-exact: unaligned rows (17x17x4, rowBytes=68/136) with WSTRB and head-skip") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w < 289w inputWords -> inputInDdr = true & multi-band!
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      Conv2D(8, 4, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2), // 8x8x4 = 64w < 170w (fits in sramA for final output!)
      Flatten()
    )
    val rng = new Random(0x5347)
    val w0  = Seq.fill(8 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(8)(160)
    val w2  = Seq.fill(4 * 3 * 3 * 8)(signExtend4(rng.nextInt(16)))
    val b2  = Seq.fill(4)(rng.nextInt(9) - 4)
    val m2  = Seq.fill(4)(140)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true),
      2 -> FoldedLayerParams(weightsInt = w2, biasesInt = b2, scaleMuls = m2, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(17, 17, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.inputInDdr, "Expected inputInDdr=true for unaligned 17x17x4")
    assert(plan.hwProfile.sramAWords == 170)
    assert(plan.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false } >= 4)
    assert(plan.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 2; case _ => false } >= 4)
    assertPassesInBounds(plan)

    val x = Array.fill(17 * 17 * 4)(rng.nextInt(15) - 7)
    val y0 = conv2dReluRef(x, 17, 17, 4, 8, 3, 1, w0, b0, m0, 9)
    val y2 = conv2dReluRef(y0, 17, 17, 8, 4, 3, 1, w2, b2, m2, 10)
    val y4 = maxPool2dRef(y2, 17, 17, 4, 2, 2)

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(17, 17, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(y4.map(_.toDouble).toSeq),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 350000
    )
  }

  test("Spatial tiling Verilator bit-exact: multi-band strided Conv2D(stride=2, pad=1)") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w < 400w inputWords -> inputInDdr=true & multi-band!
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, stride = 2, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2), // 5x5x8 = 50w < 170w
      Flatten()
    )
    val rng = new Random(0x2B2D)
    val w0  = Seq.fill(8 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(8)(160)
    val paramsMap = Map(0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true))
    val plan = FoldedPlanner.plan(I8(), Seq(20, 20, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.inputInDdr)
    assert(plan.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false } >= 2)
    assertPassesInBounds(plan)

    val x = Array.fill(20 * 20 * 4)(rng.nextInt(15) - 7)
    val y0 = new Array[Int](10 * 10 * 8)
    for (yo <- 0 until 10; xo <- 0 until 10; oc <- 0 until 8) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 4) {
        val yi = yo * 2 + ky - 1
        val xi = xo * 2 + kx - 1
        val xv = if (yi >= 0 && yi < 20 && xi >= 0 && xi < 20) x((yi * 20 + xi) * 4 + ic) else 0
        acc += xv.toLong * w0(oc * 36 + (ky * 3 + kx) * 4 + ic).toLong
      }
      y0((yo * 10 + xo) * 8 + oc) = math.max(0, clampI8(refRneShift((acc + b0(oc)) * m0(oc).toLong, 9)))
    }
    val golden = maxPool2dRef(y0, 10, 10, 8, 2, 2).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(20, 20, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 250000
    )
  }

  test("Spatial tiling Verilator bit-exact: band-tiled channel-axis Concat stays bounded in SRAM_A") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w < (12*12*2 + 12*12*2 + 12*12*4 = 1152w)
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    // Fire-like DAG: 12x12x4 -> branchA(Conv 1x1 -> 8ch) + branchB(Conv 1x1 -> 8ch) -> Concat(16ch) -> MaxPool(6x6x16=144w? wait 12/3=4 -> 4x4x16=64w)
    val graph = DagGraph(Seq(12, 12, 4)) { x =>
      val a = x.conv2d(outChannels = 8, kernelSize = 1, customWeightType = Some(I4())).relu()
      val b = x.conv2d(outChannels = 8, kernelSize = 1, customWeightType = Some(I4())).relu()
      a.concat(b, axis = -1).maxPool2d(poolSize = 3, stride = 3)
    }
    val rng = new Random(0xCA7C)
    val wA  = Seq.fill(8 * 4)(signExtend4(rng.nextInt(16)))
    val bA  = Seq.fill(8)(rng.nextInt(9) - 4)
    val mA  = Seq.fill(8)(160)
    val wB  = Seq.fill(8 * 4)(signExtend4(rng.nextInt(16)))
    val bB  = Seq.fill(8)(rng.nextInt(9) - 4)
    val mB  = Seq.fill(8)(150)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = wA, biasesInt = bA, scaleMuls = mA, shift = 9, isW4 = true),
      2 -> FoldedLayerParams(weightsInt = wB, biasesInt = bB, scaleMuls = mB, shift = 9, isW4 = true)
    )
    val plan = FoldedPlanner.planGraph(I8(), graph, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.sramAWords == 170, s"Expected bounded sramA=170w, got ${plan.hwProfile.sramAWords}")
    val catPasses = plan.passes.collect { case c: ConcatPassDesc => c }
    assert(catPasses.length >= 4, s"Expected multi-band Concat passes, got ${catPasses.length}")
    assertPassesInBounds(plan)

    val x = Array.fill(12 * 12 * 4)(rng.nextInt(15) - 7)
    val yA = conv2dReluRef(x, 12, 12, 4, 8, 1, 0, wA, bA, mA, 9)
    val yB = conv2dReluRef(x, 12, 12, 4, 8, 1, 0, wB, bB, mB, 9)
    val yCat = new Array[Int](12 * 12 * 16)
    for (p <- 0 until 144) {
      Array.copy(yA, p * 8, yCat, p * 16, 8)
      Array.copy(yB, p * 8, yCat, p * 16 + 8, 8)
    }
    val golden = maxPool2dRef(yCat, 12, 12, 16, 3, 3).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(12, 12, 4), modelGraph = Some(graph),
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 250000
    )
  }

  test("Spatial tiling Verilator bit-exact: dense RGB (C=3) input streams from DDR3 with multi-band Conv2D") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w < 20*20*1 = 400w RGB dense input
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    // wIn=20, C=3 -> rowBytes = 60 (4-byte aligned, unaligned to 16-byte AXI beat!)
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(3, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, stride = 2, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2), // 5x5x8 = 50w
      Flatten()
    )
    val rng = new Random(0x26B3)
    val w0  = Seq.fill(8 * 3 * 3 * 3)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(8)(160)
    val paramsMap = Map(0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true))
    val plan = FoldedPlanner.plan(I8(), Seq(20, 20, 3), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.sramAWords == 170, s"Expected bounded sramA=170w, got ${plan.hwProfile.sramAWords}")
    assert(plan.inputInDdr, "Expected dense RGB 20x20x3 input to stream directly from inputDdrAddr")
    assert(plan.passes.count { case g: GemmPassDesc => g.srcLayerIdx == 0; case _ => false } >= 2)
    assertPassesInBounds(plan)

    val x = Array.fill(20 * 20 * 3)(rng.nextInt(15) - 7)
    val y0 = new Array[Int](10 * 10 * 8)
    for (yo <- 0 until 10; xo <- 0 until 10; oc <- 0 until 8) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 3) {
        val yi = yo * 2 + ky - 1
        val xi = xo * 2 + kx - 1
        val xv = if (yi >= 0 && yi < 20 && xi >= 0 && xi < 20) x((yi * 20 + xi) * 3 + ic) else 0
        acc += xv.toLong * w0(oc * 27 + (ky * 3 + kx) * 3 + ic).toLong
      }
      y0((yo * 10 + xo) * 8 + oc) = math.max(0, clampI8(refRneShift((acc + b0(oc)) * m0(oc).toLong, 9)))
    }
    val golden = maxPool2dRef(y0, 10, 10, 8, 2, 2).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(20, 20, 3), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 250000
    )
  }

  test("Spatial tiling Verilator bit-exact: streamed GlobalAveragePool (13x13x16 -> 1x1x16) stays bounded in SRAM_A") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w << 13*13*4 = 676w
      spatialTiling = true,
      rounding = RoundingMode.Rne
    )
    // Use Conv2D(1x1) -> ReLU -> AvgPool2D(13, 13) so GAP input is spilled to DDR3 and streamed in chunks
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 16, 1, padTop = 0, padLeft = 0, padBottom = 0, padRight = 0, customWeightType = Some(I4())),
      ReLU(),
      AvgPool2D(13, 13)
    )
    val rng = new Random(0x6A91)
    val w0  = Seq.fill(16 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(16)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(16)(160)
    val paramsMap = Map(0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true))
    val plan = FoldedPlanner.plan(I8(), Seq(13, 13, 4), spec, paramsMap, engCfg, axiCfg.dataWidth)
    assert(plan.hwProfile.sramAWords == 170, s"Expected bounded sramA=170w, got ${plan.hwProfile.sramAWords}")
    val gapPasses = plan.passes.collect { case g: GlobalAvgPassDesc => g }
    assert(gapPasses.length >= 2, s"Expected multi-chunk GlobalAvgPassDesc, got ${gapPasses.length}")
    assertPassesInBounds(plan)

    val x  = Array.fill(13 * 13 * 4)(rng.nextInt(17) - 8)
    val y0 = conv2dReluRef(x, 13, 13, 4, 16, 1, 0, w0, b0, m0, 9)
    val maxAbs = BigInt(1) << 31
    val golden = (0 until 16).map { c =>
      var sum = 0L
      for (p <- 0 until 169) sum += y0(p * 16 + c).toLong
      clampI8(spinalML.ops.RequantizeMath.divByConstScalar(sum, 169, maxAbs, RoundingMode.Rne).toInt).toDouble
    }

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(13, 13, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 350000
    )
  }

  test("Spatial tiling Verilator bit-exact: streamInstrFromDdr fetches instructions from model.bin in DDR3") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (16, 8, 64),
      onChipSramBudgetBytes = 1024, // sramAWords = 170w -> multi-band spill + DDR3 instr fetch
      spatialTiling = true,
      streamInstrFromDdr = Some(true),
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(4, 8, 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, stride = 2, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(2, 2),
      Flatten(),
      Linear(5 * 5 * 8, 4, customWeightType = Some(I4()))
    )
    val rng = new Random(0x1157)
    val w0  = Seq.fill(8 * 3 * 3 * 4)(signExtend4(rng.nextInt(16)))
    val b0  = Seq.fill(8)(rng.nextInt(9) - 4)
    val m0  = Seq.fill(8)(160)
    val w4  = Seq.fill(4 * 200)(signExtend4(rng.nextInt(16)))
    val b4  = Seq.fill(4)(rng.nextInt(9) - 4)
    val m4  = Seq.fill(4)(120)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 9, isW4 = true),
      4 -> FoldedLayerParams(weightsInt = w4, biasesInt = b4, scaleMuls = m4, shift = 10, isW4 = true)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(20, 20, 4), spec, paramsMap, engCfg, axiCfg.dataWidth, hasDdr = true)
    assert(plan.streamInstrFromDdr, "Expected streamInstrFromDdr=true")
    assert(plan.instrBytes > 0 && plan.instrStrideBytes >= 16 && plan.instrStrideBytes % 16 == 0)
    assert(plan.instrDdrOffsetBytes + plan.instrBytes == plan.totalBlobBytes)

    val x = Array.fill(20 * 20 * 4)(rng.nextInt(15) - 7)
    val y0 = new Array[Int](10 * 10 * 8)
    for (yo <- 0 until 10; xo <- 0 until 10; oc <- 0 until 8) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 4) {
        val yi = yo * 2 + ky - 1
        val xi = xo * 2 + kx - 1
        val xv = if (yi >= 0 && yi < 20 && xi >= 0 && xi < 20) x((yi * 20 + xi) * 4 + ic) else 0
        acc += xv.toLong * w0(oc * 36 + (ky * 3 + kx) * 4 + ic).toLong
      }
      y0((yo * 10 + xo) * 8 + oc) = math.max(0, clampI8(refRneShift((acc + b0(oc)) * m0(oc).toLong, 9)))
    }
    val y2 = maxPool2dRef(y0, 10, 10, 8, 2, 2)
    val golden = linearRef(y2, 200, 4, w4, b4, m4, 10).map(_.toDouble).toSeq

    val blob    = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 20), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(20, 20, 4), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 350000
    )
  }

  test("Spatial tiling Verilator repro: SqueezeNet-like 3ch dense I8 Conv2D(pad=0,stride=2) + spill + DDR instr") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val engCfg = EngineConfig.GemmFolded(
      macN = 4, macK = 4, vecLanes = 1, tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 2048,
      spatialTiling = true,
      streamInstrFromDdr = Some(true),
      useBramBiasMul = Some(true),
      rounding = RoundingMode.Rne
    )
    val spec: Seq[LayerSpec] = Seq(
      Conv2D(3, 64, 3, stride = 2),
      ReLU(),
      MaxPool2D(3, 2),
      Flatten(),
      Linear(5 * 5 * 64, 8)
    )
    val rng = new Random(0x5A17)
    val w0 = Seq.fill(64 * 3 * 3 * 3)(rng.nextInt(15) - 7)
    val b0 = Seq.fill(64)(rng.nextInt(9) - 4)
    val m0 = Seq.fill(64)(160)
    val w4 = Seq.fill(8 * 5 * 5 * 64)(rng.nextInt(15) - 7)
    val b4 = Seq.fill(8)(rng.nextInt(9) - 4)
    val m4 = Seq.fill(8)(120)
    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = m0, shift = 10, isW4 = false),
      4 -> FoldedLayerParams(weightsInt = w4, biasesInt = b4, scaleMuls = m4, shift = 11, isW4 = false)
    )
    val plan = FoldedPlanner.plan(I8(), Seq(24, 24, 3), spec, paramsMap, engCfg, axiCfg.dataWidth, hasDdr = true)
    assert(plan.streamInstrFromDdr)
    assert(plan.useBramBiasMul)
    assertPassesInBounds(plan)
    println(s"[REPRO] passes=${plan.passes.length}, sramAWords=${plan.hwProfile.sramAWords}, opcodes=${plan.passes.take(6).map(_.getClass.getSimpleName)}")

    val x = Array.fill(24 * 24 * 3)(rng.nextInt(15) - 7)
    val y0 = new Array[Int](11 * 11 * 64)
    for (yo <- 0 until 11; xo <- 0 until 11; oc <- 0 until 64) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 3) {
        val xv = x(((yo * 2 + ky) * 24 + (xo * 2 + kx)) * 3 + ic)
        acc += xv.toLong * w0(oc * 27 + (ky * 3 + kx) * 3 + ic).toLong
      }
      y0((yo * 11 + xo) * 64 + oc) = math.max(0, clampI8(refRneShift((acc + b0(oc)) * m0(oc).toLong, 10)))
    }
    val y2 = maxPool2dRef(y0, 11, 11, 64, 3, 2)
    val golden = linearRef(y2, 5 * 5 * 64, 8, w4, b4, m4, 11).map(_.toDouble).toSeq

    val blob = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)
    val memSpec = MemorySpec(capacityBytes = Some(1L << 21), spillBase = Some(0x80000L))
    val compiled = SimConfig.compile(
      new Accelerator(
        dataType = I8(), inputShape = Seq(24, 24, 3), modelSpec = spec,
        axiConfig = axiCfg, memory = memSpec, engineConfig = engCfg, foldedParams = paramsMap
      )
    )
    UniversalTestHarness.run(
      compiled = compiled,
      weightsWords = bytesToWords(blob, 8),
      imageWords = bytesToWords(x.map(_.toByte), 8),
      expectedLogits = Some(golden),
      imgBase = 0x10000L,
      weightBase = 0x20000L,
      timeoutCycles = 1500000
    )
  }
}
