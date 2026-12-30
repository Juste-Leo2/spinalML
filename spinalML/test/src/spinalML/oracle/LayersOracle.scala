// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.RoundingMode
import spinalML.dtypes._
import spinalML.layers.{BatchNorm1D, Conv1DLayer, Conv2DLayer, LayerNorm1D, LinearLayer}
import spinalML.ops.MatmulOp
import spinalML.oracle.OracleHarness._
import spinalML.utils.MathLUTs

import scala.util.Random

/** Layers RTL oracle trace generators (Linear, MatMul, Conv1D, Conv2D, BatchNorm, LayerNorm). */
object LayersOracle {

  private def transposeRowMajor(flat: Seq[Long], rows: Int, cols: Int): Seq[Long] =
    for (c <- 0 until cols; r <- 0 until rows) yield flat(r * cols + c)

  private def sintParams(bits: Int, n: Int, seedBase: Long, fixed: Seq[Int] = Seq(1, -2, 0, -1)): Seq[Long] = {
    val rng = new Random(seedBase)
    val minV = -(1 << (bits - 1))
    val maxV = (1 << (bits - 1)) - 1
    val span = (maxV - minV + 1) min 1024
    val base = minV max -512
    val f = (fixed ++ Seq(maxV, minV)).take(n)
    (f ++ Seq.fill((n - f.length) max 0)(base + rng.nextInt(span))).map(encodeSIntBits(_, bits))
  }

  private def uintParams(bits: Int, n: Int, seedBase: Long, fixed: Seq[Int] = Seq(0, 1, 2)): Seq[Long] = {
    val rng = new Random(seedBase)
    val maxV = (1 << bits) - 1
    val f = (fixed ++ Seq(maxV)).take(n)
    (f ++ Seq.fill((n - f.length) max 0)(rng.nextInt(maxV + 1))).map(encodeUIntBits(_, bits))
  }

  private def floatPool(
    expBits: Int, mantBits: Int, n: Int, seedBase: Long,
    pool: Seq[Double] = Seq(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
  ): Seq[Long] = {
    val rng = new Random(seedBase)
    Seq.fill(n)(pool(rng.nextInt(pool.length))).map(encodeFloatBits(expBits, mantBits, _))
  }

  // ---------------------------------------------------------------------------
  // LinearLayer
  // ---------------------------------------------------------------------------

  private def runLinearCore[T <: Data, TAcc <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, accDtypeName: String,
    dtypeFn: () => HardType[T], accFn: () => HardType[TAcc],
    m: Int, k: Int, n: Int, lanes: Int,
    aBits: Seq[Long], wBits: Seq[Long], bBits: Seq[Long],
    parallelN: Boolean, temporal: Int
  ): Unit = {
    val wColMajor = transposeRowMajor(wBits, k, n)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]

    simConfig(caseId)
      .compile(LinearLayer(dtypeFn(), dtypeFn(), accFn(), Seq(m, k), Seq(k, n),
        lanes = lanes, parallelN = parallelN, temporal = temporal))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.biasReArm #= false
        dut.io.a.stream.valid #= false
        dut.io.w.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvW = fork { driveLinePaddedTensor(dut.io.w, dut.clockDomain, wColMajor, n, k, lanes, new Random(seedBase ^ 0x11L)) }
        val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(seedBase ^ 0x22L)) }
        val drvA = fork { driveLinePaddedTensor(dut.io.a, dut.clockDomain, aBits, m, k, lanes, new Random(seedBase ^ 0x33L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, m * n, 1, new Random(seedBase ^ 0x44L))
        drvW.join(); drvB.join(); drvA.join()
      }

    writeCaseJson(cfg.outDir, caseId, "linear", dtypeName, accDtypeName, cfg.seed,
      Map("M" -> m, "K" -> k, "N" -> n, "lanes" -> lanes, "parallelN" -> parallelN, "temporal" -> temporal),
      Seq(("a", Seq(m, k), aBits), ("w", Seq(k, n), wBits), ("b", Seq(1, n), bBits)),
      Seq(("y", Seq(m, n), yBits)))
  }

  private def runLinearSInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[SInt],
    m: Int, k: Int, n: Int, lanes: Int, parallelN: Boolean = false, temporal: Int = 0
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(seedBase)
    val aBits = sintParams(bits, m * k, seedBase ^ 1L)
    val wBits = sintParams(bits, k * n, seedBase ^ 2L, Seq(2, -1, 0, 1))
    val bBits = Seq.fill(n)(rng.nextInt(201) - 100).map(encodeSIntBits(_, 32))
    runLinearCore(cfg, caseId, dtypeName, "I32", dtypeFn, () => I32(), m, k, n, lanes, aBits, wBits, bBits, parallelN, temporal)
  }

  private def runLinearUInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[UInt],
    m: Int, k: Int, n: Int, lanes: Int
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(seedBase)
    val aBits = uintParams(bits, m * k, seedBase ^ 1L)
    val wBits = uintParams(bits, k * n, seedBase ^ 2L, Seq(1, 0, 3))
    val bBits = Seq.fill(n)(rng.nextInt(100)).map(encodeUIntBits(_, 32))
    runLinearCore(cfg, caseId, dtypeName, "U32", dtypeFn, () => UInt(32 bits), m, k, n, lanes, aBits, wBits, bBits, parallelN = false, temporal = 0)
  }

  private def runLinearFloat(
    cfg: OracleConfig, caseId: String, dtypeName: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    m: Int, k: Int, n: Int, lanes: Int, parallelN: Boolean = false, temporal: Int = 0,
    pool: Seq[Double] = Seq(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    biasPool: Seq[Double] = Seq(-1.25, -0.5, 0.0, 0.5, 1.25)
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = floatPool(expBits, mantBits, m * k, seedBase ^ 1L, pool)
    val wBits = floatPool(expBits, mantBits, k * n, seedBase ^ 2L, pool)
    val bBits = floatPool(expBits, mantBits, n, seedBase ^ 3L, biasPool)
    runLinearCore(cfg, caseId, dtypeName, dtypeName, dtypeFn, dtypeFn, m, k, n, lanes, aBits, wBits, bBits, parallelN, temporal)
  }

  // ---------------------------------------------------------------------------
  // MatmulOp
  // ---------------------------------------------------------------------------

  private def runMatmulCore[T <: Data, TAcc <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, accDtypeName: String,
    dtypeFn: () => HardType[T], accFn: () => HardType[TAcc],
    m: Int, k: Int, n: Int, lanes: Int,
    aBits: Seq[Long], bBits: Seq[Long],
    parallelN: Boolean, temporal: Int
  ): Unit = {
    val bColMajor = transposeRowMajor(bBits, k, n)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]

    simConfig(caseId)
      .compile(MatmulOp(dtypeFn(), accFn(), Seq(m, k), Seq(k, n),
        lanes = lanes, parallelN = parallelN, temporal = temporal))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.a.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.c.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvB = fork { driveLinePaddedTensor(dut.io.b, dut.clockDomain, bColMajor, n, k, lanes, new Random(seedBase ^ 0x11L)) }
        val drvA = fork { driveLinePaddedTensor(dut.io.a, dut.clockDomain, aBits, m, k, lanes, new Random(seedBase ^ 0x22L)) }
        cBits = collectTensor(dut.io.c, dut.clockDomain, m * n, 1, new Random(seedBase ^ 0x33L))
        drvB.join(); drvA.join()
      }

    writeCaseJson(cfg.outDir, caseId, "matmul", dtypeName, accDtypeName, cfg.seed,
      Map("M" -> m, "K" -> k, "N" -> n, "lanes" -> lanes, "parallelN" -> parallelN, "temporal" -> temporal),
      Seq(("a", Seq(m, k), aBits), ("b", Seq(k, n), bBits)),
      Seq(("c", Seq(m, n), cBits)))
  }

  private def runMatmulSInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[SInt],
    m: Int, k: Int, n: Int, lanes: Int, parallelN: Boolean = false, temporal: Int = 0
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runMatmulCore(cfg, caseId, dt, "I32", dtypeFn, () => I32(), m, k, n, lanes,
      sintParams(bits, m * k, sb ^ 1L), sintParams(bits, k * n, sb ^ 2L, Seq(2, -1, 0, 1)), parallelN, temporal)
  }

  private def runMatmulUInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[UInt],
    m: Int, k: Int, n: Int, lanes: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runMatmulCore(cfg, caseId, dt, "U32", dtypeFn, () => UInt(32 bits), m, k, n, lanes,
      uintParams(bits, m * k, sb ^ 1L), uintParams(bits, k * n, sb ^ 2L, Seq(1, 0, 3)), parallelN = false, temporal = 0)
  }

  private def runMatmulFloat(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    m: Int, k: Int, n: Int, lanes: Int, parallelN: Boolean = false, temporal: Int = 0,
    pool: Seq[Double] = Seq(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runMatmulCore(cfg, caseId, dt, dt, dtypeFn, dtypeFn, m, k, n, lanes,
      floatPool(expBits, mantBits, m * k, sb ^ 1L, pool), floatPool(expBits, mantBits, k * n, sb ^ 2L, pool), parallelN, temporal)
  }

  // ---------------------------------------------------------------------------
  // Conv1DLayer
  // ---------------------------------------------------------------------------

  private def runConv1DCore[T <: Data, TAcc <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, accDtypeName: String,
    dtypeFn: () => HardType[T], accFn: () => HardType[TAcc],
    lIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int, convOutLanes: Int,
    xBits: Seq[Long], wBits: Seq[Long], bBits: Seq[Long],
    parallelN: Boolean, temporal: Int
  ): Unit = {
    val winSize = k * inC
    val lOut = lIn - k + 1
    val wColMajor = transposeRowMajor(wBits, winSize, outC)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]

    simConfig(caseId)
      .compile(Conv1DLayer(dtypeFn(), accFn(), lIn, inC, outC, k, outLanes = outLanes,
        parallelN = parallelN, temporal = temporal, inLanes = inLanes, convOutLanes = convOutLanes))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.x.stream.valid #= false
        dut.io.w.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvW = fork { driveLinePaddedTensor(dut.io.w, dut.clockDomain, wColMajor, outC, winSize, outLanes, new Random(seedBase ^ 0x11L)) }
        val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(seedBase ^ 0x22L)) }
        val drvX = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, inLanes, new Random(seedBase ^ 0x33L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, lOut * outC, convOutLanes, new Random(seedBase ^ 0x44L))
        drvW.join(); drvB.join(); drvX.join()
      }

    writeCaseJson(cfg.outDir, caseId, "conv1d", dtypeName, accDtypeName, cfg.seed,
      Map("L_in" -> lIn, "inC" -> inC, "outC" -> outC, "K" -> k, "outLanes" -> outLanes,
          "inLanes" -> inLanes, "convOutLanes" -> convOutLanes, "parallelN" -> parallelN, "temporal" -> temporal),
      Seq(("x", Seq(lIn, inC), xBits), ("w", Seq(winSize, outC), wBits), ("b", Seq(1, outC), bBits)),
      Seq(("y", Seq(lOut, outC), yBits)))
  }

  private def runConv1DSInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[SInt],
    lIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int = 1, convOutLanes: Int = 1,
    parallelN: Boolean = false, temporal: Int = 0
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val bBits = Seq.fill(outC)(rng.nextInt(101) - 50).map(encodeSIntBits(_, 32))
    runConv1DCore(cfg, caseId, dt, "I32", dtypeFn, () => I32(), lIn, inC, outC, k, outLanes, inLanes, convOutLanes,
      sintParams(bits, lIn * inC, sb ^ 1L), sintParams(bits, k * inC * outC, sb ^ 2L, Seq(2, -1, 0, 1)), bBits, parallelN, temporal)
  }

  private def runConv1DUInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[UInt],
    lIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val bBits = Seq.fill(outC)(rng.nextInt(50)).map(encodeUIntBits(_, 32))
    runConv1DCore(cfg, caseId, dt, "U32", dtypeFn, () => UInt(32 bits), lIn, inC, outC, k, outLanes, 1, 1,
      uintParams(bits, lIn * inC, sb ^ 1L), uintParams(bits, k * inC * outC, sb ^ 2L, Seq(1, 0, 2)), bBits, parallelN = false, temporal = 0)
  }

  private def runConv1DFloat(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    lIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int = 1, convOutLanes: Int = 1,
    parallelN: Boolean = false, temporal: Int = 0,
    pool: Seq[Double] = Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
    biasPool: Seq[Double] = Seq(-1.0, -0.5, 0.0, 0.5, 1.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runConv1DCore(cfg, caseId, dt, dt, dtypeFn, dtypeFn, lIn, inC, outC, k, outLanes, inLanes, convOutLanes,
      floatPool(expBits, mantBits, lIn * inC, sb ^ 1L, pool),
      floatPool(expBits, mantBits, k * inC * outC, sb ^ 2L, pool),
      floatPool(expBits, mantBits, outC, sb ^ 3L, biasPool), parallelN, temporal)
  }

  // ---------------------------------------------------------------------------
  // Conv2DLayer
  // ---------------------------------------------------------------------------

  private def runConv2DCore[T <: Data, TAcc <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, accDtypeName: String,
    dtypeFn: () => HardType[T], accFn: () => HardType[TAcc],
    h: Int, wIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int, convOutLanes: Int,
    xBits: Seq[Long], wBits: Seq[Long], bBits: Seq[Long],
    parallelN: Boolean, temporal: Int
  ): Unit = {
    val winSize = k * k * inC
    val hOut = h - k + 1
    val wOut = wIn - k + 1
    val wColMajor = transposeRowMajor(wBits, winSize, outC)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]

    simConfig(caseId)
      .compile(Conv2DLayer(dtypeFn(), accFn(), h, wIn, inC, outC, k, outLanes = outLanes,
        parallelN = parallelN, temporal = temporal, inLanes = inLanes, convOutLanes = convOutLanes))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.biasReArm #= false
        dut.io.x.stream.valid #= false
        dut.io.w.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvW = fork { driveLinePaddedTensor(dut.io.w, dut.clockDomain, wColMajor, outC, winSize, outLanes, new Random(seedBase ^ 0x11L)) }
        val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(seedBase ^ 0x22L)) }
        val drvX = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, inLanes, new Random(seedBase ^ 0x33L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, hOut * wOut * outC, convOutLanes, new Random(seedBase ^ 0x44L))
        drvW.join(); drvB.join(); drvX.join()
      }

    writeCaseJson(cfg.outDir, caseId, "conv2d", dtypeName, accDtypeName, cfg.seed,
      Map("H" -> h, "W_in" -> wIn, "inC" -> inC, "outC" -> outC, "K" -> k, "outLanes" -> outLanes,
          "inLanes" -> inLanes, "convOutLanes" -> convOutLanes, "parallelN" -> parallelN, "temporal" -> temporal),
      Seq(("x", Seq(h, wIn, inC), xBits), ("w", Seq(winSize, outC), wBits), ("b", Seq(1, outC), bBits)),
      Seq(("y", Seq(hOut, wOut, outC), yBits)))
  }

  private def runConv2DSInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[SInt],
    h: Int, wIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int = 1, convOutLanes: Int = 1,
    parallelN: Boolean = false, temporal: Int = 0
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val bBits = Seq.fill(outC)(rng.nextInt(101) - 50).map(encodeSIntBits(_, 32))
    runConv2DCore(cfg, caseId, dt, "I32", dtypeFn, () => I32(), h, wIn, inC, outC, k, outLanes, inLanes, convOutLanes,
      sintParams(bits, h * wIn * inC, sb ^ 1L), sintParams(bits, k * k * inC * outC, sb ^ 2L, Seq(2, -1, 0, 1)), bBits, parallelN, temporal)
  }

  private def runConv2DUInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[UInt],
    h: Int, wIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val bBits = Seq.fill(outC)(rng.nextInt(50)).map(encodeUIntBits(_, 32))
    runConv2DCore(cfg, caseId, dt, "U32", dtypeFn, () => UInt(32 bits), h, wIn, inC, outC, k, outLanes, 1, 1,
      uintParams(bits, h * wIn * inC, sb ^ 1L), uintParams(bits, k * k * inC * outC, sb ^ 2L, Seq(1, 0, 2)), bBits, parallelN = false, temporal = 0)
  }

  private def runConv2DFloat(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    h: Int, wIn: Int, inC: Int, outC: Int, k: Int, outLanes: Int, inLanes: Int = 1, convOutLanes: Int = 1,
    parallelN: Boolean = false, temporal: Int = 0,
    pool: Seq[Double] = Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
    biasPool: Seq[Double] = Seq(-1.0, -0.5, 0.0, 0.5, 1.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runConv2DCore(cfg, caseId, dt, dt, dtypeFn, dtypeFn, h, wIn, inC, outC, k, outLanes, inLanes, convOutLanes,
      floatPool(expBits, mantBits, h * wIn * inC, sb ^ 1L, pool),
      floatPool(expBits, mantBits, k * k * inC * outC, sb ^ 2L, pool),
      floatPool(expBits, mantBits, outC, sb ^ 3L, biasPool), parallelN, temporal)
  }

  // ---------------------------------------------------------------------------
  // BatchNorm1D
  // ---------------------------------------------------------------------------

  private def runBatchNormCore[T <: Data](
    cfg: OracleConfig, caseId: String, dt: String, dtypeFn: () => HardType[T],
    seqLen: Int, channels: Int, shift: Int,
    xBits: Seq[Long], gammaBits: Seq[Long], betaBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]

    simConfig(caseId).compile(BatchNorm1D(dtypeFn(), channels, seqLen, shift)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.reArm #= false
      dut.io.gamma.stream.valid #= false
      dut.io.beta.stream.valid #= false
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)

      val drvG = fork { driveTensor(dut.io.gamma, dut.clockDomain, gammaBits, channels, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(dut.io.beta, dut.clockDomain, betaBits, channels, new Random(seedBase ^ 0x22L)) }
      val drvX = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, channels, new Random(seedBase ^ 0x33L)) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, seqLen * channels, channels, new Random(seedBase ^ 0x44L))
      drvG.join(); drvB.join(); drvX.join()
    }

    writeCaseJson(cfg.outDir, caseId, "batchnorm", dt, dt, cfg.seed,
      Map("seqLen" -> seqLen, "channels" -> channels, "shift" -> shift),
      Seq(("x", Seq(seqLen, channels), xBits), ("gamma", Seq(channels), gammaBits), ("beta", Seq(channels), betaBits)),
      Seq(("y", Seq(seqLen, channels), yBits)))
  }

  private def runBatchNormSInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[SInt],
    seqLen: Int, channels: Int, shift: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runBatchNormCore(cfg, caseId, dt, dtypeFn, seqLen, channels, shift,
      sintParams(bits, seqLen * channels, sb ^ 1L),
      sintParams(bits, channels, sb ^ 2L, Seq(2, -3)),
      sintParams(bits, channels, sb ^ 3L, Seq(4, -5)))
  }

  private def runBatchNormUInt(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, dtypeFn: () => HardType[UInt],
    seqLen: Int, channels: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val lim = if (bits <= 4) 3 else 12
    val xBits = Seq.fill(seqLen * channels)(rng.nextInt(lim + 1)).map(encodeUIntBits(_, bits))
    val gBits = Seq.fill(channels)(rng.nextInt(lim + 1)).map(encodeUIntBits(_, bits))
    val bBits = Seq.fill(channels)(rng.nextInt(lim + 1)).map(encodeUIntBits(_, bits))
    runBatchNormCore(cfg, caseId, dt, dtypeFn, seqLen, channels, 0, xBits, gBits, bBits)
  }

  private def runBatchNormFloat(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    seqLen: Int, channels: Int,
    pool: Seq[Double] = Seq(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    runBatchNormCore(cfg, caseId, dt, dtypeFn, seqLen, channels, 0,
      floatPool(expBits, mantBits, seqLen * channels, sb ^ 1L, pool),
      floatPool(expBits, mantBits, channels, sb ^ 2L, pool),
      floatPool(expBits, mantBits, channels, sb ^ 3L, pool))
  }

  // ---------------------------------------------------------------------------
  // LayerNorm1D
  // ---------------------------------------------------------------------------

  private def runLayerNormCore[T <: Data](
    cfg: OracleConfig, caseId: String, dt: String, dtypeFn: () => HardType[T],
    seqLen: Int, channels: Int, eps: Double,
    xBits: Seq[Long], gammaBits: Seq[Long], betaBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]

    simConfig(caseId).compile(LayerNorm1D(dtypeFn(), channels, seqLen)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.reArm #= false
      dut.io.gamma.stream.valid #= false
      dut.io.beta.stream.valid #= false
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)

      val drvG = fork { driveTensor(dut.io.gamma, dut.clockDomain, gammaBits, channels, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(dut.io.beta, dut.clockDomain, betaBits, channels, new Random(seedBase ^ 0x22L)) }
      val drvX = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, channels, new Random(seedBase ^ 0x33L)) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, seqLen * channels, channels, new Random(seedBase ^ 0x44L))
      drvG.join(); drvB.join(); drvX.join()
    }

    writeCaseJson(cfg.outDir, caseId, "layernorm", dt, dt, cfg.seed,
      Map("seqLen" -> seqLen, "channels" -> channels, "eps" -> eps),
      Seq(("x", Seq(seqLen, channels), xBits), ("gamma", Seq(channels), gammaBits), ("beta", Seq(channels), betaBits)),
      Seq(("y", Seq(seqLen, channels), yBits)))
  }

  private def runLayerNormFloat(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    seqLen: Int, channels: Int,
    xPool: Seq[Double] = Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0),
    gPool: Seq[Double] = Seq(-1.0, 0.5, 1.0, 1.5),
    bPool: Seq[Double] = Seq(-1.0, -0.5, 0.0, 0.5, 1.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val epsRaw = MathLUTs.floatEncodeFn(expBits, mantBits)(1e-5)
    val epsLit = if (epsRaw != 0) epsRaw.toInt else (1 << mantBits)
    val epsVal = MathLUTs.floatValFn(expBits, mantBits)(epsLit)
    runLayerNormCore(cfg, caseId, dt, dtypeFn, seqLen, channels, epsVal,
      floatPool(expBits, mantBits, seqLen * channels, sb ^ 1L, xPool),
      floatPool(expBits, mantBits, channels, sb ^ 2L, gPool),
      floatPool(expBits, mantBits, channels, sb ^ 3L, bPool))
  }

  private def runLayerNormIntUnitVar(
    cfg: OracleConfig, caseId: String, dt: String, bits: Int, signed: Boolean,
    dtypeFn: () => HardType[Data], seqLen: Int, channels: Int
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(sb)
    val encode: Int => Long = if (signed) encodeSIntBits(_, bits) else encodeUIntBits(_, bits)
    // Pick per-row alternating [m-1, m+1, ...] so var == 1 and rsqrt(1) == 1 without integer square overflow
    val xInts = (0 until seqLen).flatMap { r =>
      val mean = if (signed) (rng.nextInt(11) - 5) else (2 + rng.nextInt(8))
      (0 until channels).map(c => if (c % 2 == 0) mean - 1 else mean + 1)
    }
    val gInts = Seq.fill(channels)(if (signed) (rng.nextInt(5) - 2) else (1 + rng.nextInt(3)))
    val bInts = Seq.fill(channels)(if (signed) (rng.nextInt(7) - 3) else rng.nextInt(4))
    runLayerNormCore(cfg, caseId, dt, dtypeFn, seqLen, channels, 0.0,
      xInts.map(encode), gInts.map(encode), bInts.map(encode))
  }

  val specs: Seq[OracleSpec] = Seq(
    // Linear: 9 dtypes base (M=3, K=4, N=2, lanes=2) + 10 variations
    OracleSpec("linear_i4_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i4_m3k4n2", "I4", 4, () => I4(), 3, 4, 2, 2)),
    OracleSpec("linear_i8_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i8_m3k4n2", "I8", 8, () => I8(), 3, 4, 2, 2)),
    OracleSpec("linear_i16_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i16_m3k4n2", "I16", 16, () => I16(), 3, 4, 2, 2)),
    OracleSpec("linear_u4_m3k4n2", "linear", cfg => runLinearUInt(cfg, "linear_u4_m3k4n2", "U4", 4, () => U4(), 3, 4, 2, 2)),
    OracleSpec("linear_u8_m3k4n2", "linear", cfg => runLinearUInt(cfg, "linear_u8_m3k4n2", "U8", 8, () => U8(), 3, 4, 2, 2)),
    OracleSpec("linear_fp4_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp4_m3k4n2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 4, 2, 2, pool = Seq(-1.0, 0.0, 1.0), biasPool = Seq(0.0, 0.0))),
    OracleSpec("linear_fp8_e4m3_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_m3k4n2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2)),
    OracleSpec("linear_fp8_e5m2_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e5m2_m3k4n2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4, 2, 2)),
    OracleSpec("linear_bf16_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_bf16_m3k4n2", "BF16", 8, 7, () => BF16(), 3, 4, 2, 2)),
    OracleSpec("linear_i8_lanes1", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes1", "I8", 8, () => I8(), 2, 3, 2, 1)),
    OracleSpec("linear_i8_lanes4", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes4", "I8", 8, () => I8(), 2, 8, 2, 4)),
    OracleSpec("linear_i8_lanes3_k5", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes3_k5", "I8", 8, () => I8(), 2, 5, 3, 3)),
    OracleSpec("linear_i8_parallelN", "linear", cfg => runLinearSInt(cfg, "linear_i8_parallelN", "I8", 8, () => I8(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("linear_i8_temporal1", "linear", cfg => runLinearSInt(cfg, "linear_i8_temporal1", "I8", 8, () => I8(), 3, 4, 2, 2, temporal = 1)),
    OracleSpec("linear_fp8_e4m3_lanes1", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3, 2, 1)),
    OracleSpec("linear_fp8_e4m3_lanes4", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 8, 2, 4)),
    OracleSpec("linear_fp8_e4m3_lanes3_k5", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes3_k5", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 5, 3, 3)),
    OracleSpec("linear_fp8_e4m3_parallelN", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_parallelN", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("linear_fp8_e4m3_temporal1", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_temporal1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2, temporal = 1)),

    // MatmulOp: 9 dtypes base + 8 variations
    OracleSpec("matmul_i4_m3k4n2", "matmul", cfg => runMatmulSInt(cfg, "matmul_i4_m3k4n2", "I4", 4, () => I4(), 3, 4, 2, 2)),
    OracleSpec("matmul_i8_m3k4n2", "matmul", cfg => runMatmulSInt(cfg, "matmul_i8_m3k4n2", "I8", 8, () => I8(), 3, 4, 2, 2)),
    OracleSpec("matmul_i16_m3k4n2", "matmul", cfg => runMatmulSInt(cfg, "matmul_i16_m3k4n2", "I16", 16, () => I16(), 3, 4, 2, 2)),
    OracleSpec("matmul_u4_m3k4n2", "matmul", cfg => runMatmulUInt(cfg, "matmul_u4_m3k4n2", "U4", 4, () => U4(), 3, 4, 2, 2)),
    OracleSpec("matmul_u8_m3k4n2", "matmul", cfg => runMatmulUInt(cfg, "matmul_u8_m3k4n2", "U8", 8, () => U8(), 3, 4, 2, 2)),
    OracleSpec("matmul_fp4_m3k4n2", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp4_m3k4n2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 4, 2, 2, pool = Seq(-1.0, 0.0, 1.0))),
    OracleSpec("matmul_fp8_e4m3_m3k4n2", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e4m3_m3k4n2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2)),
    OracleSpec("matmul_fp8_e5m2_m3k4n2", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e5m2_m3k4n2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4, 2, 2)),
    OracleSpec("matmul_bf16_m3k4n2", "matmul", cfg => runMatmulFloat(cfg, "matmul_bf16_m3k4n2", "BF16", 8, 7, () => BF16(), 3, 4, 2, 2)),
    OracleSpec("matmul_i8_lanes1", "matmul", cfg => runMatmulSInt(cfg, "matmul_i8_lanes1", "I8", 8, () => I8(), 2, 3, 2, 1)),
    OracleSpec("matmul_i8_lanes3_k5", "matmul", cfg => runMatmulSInt(cfg, "matmul_i8_lanes3_k5", "I8", 8, () => I8(), 2, 5, 3, 3)),
    OracleSpec("matmul_i8_parallelN", "matmul", cfg => runMatmulSInt(cfg, "matmul_i8_parallelN", "I8", 8, () => I8(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("matmul_i8_temporal1", "matmul", cfg => runMatmulSInt(cfg, "matmul_i8_temporal1", "I8", 8, () => I8(), 3, 4, 2, 2, temporal = 1)),
    OracleSpec("matmul_fp8_e4m3_lanes1", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3, 2, 1)),
    OracleSpec("matmul_fp8_e4m3_lanes3_k5", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e4m3_lanes3_k5", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 5, 3, 3)),
    OracleSpec("matmul_fp8_e4m3_parallelN", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e4m3_parallelN", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("matmul_fp8_e4m3_temporal1", "matmul", cfg => runMatmulFloat(cfg, "matmul_fp8_e4m3_temporal1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2, temporal = 1)),

    // Conv1DLayer: 9 dtypes base + 6 variations
    OracleSpec("conv1d_i4_base", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i4_base", "I4", 4, () => I4(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_i8_base", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i8_base", "I8", 8, () => I8(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_i16_base", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i16_base", "I16", 16, () => I16(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_u4_base", "conv1d", cfg => runConv1DUInt(cfg, "conv1d_u4_base", "U4", 4, () => U4(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_u8_base", "conv1d", cfg => runConv1DUInt(cfg, "conv1d_u8_base", "U8", 8, () => U8(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_fp4_base", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp4_base", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 6, 2, 2, 3, 2, pool = Seq(-1.0, 0.0, 1.0), biasPool = Seq(0.0, 0.0))),
    OracleSpec("conv1d_fp8_e4m3_base", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp8_e4m3_base", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_fp8_e5m2_base", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp8_e5m2_base", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_bf16_base", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_bf16_base", "BF16", 8, 7, () => BF16(), 6, 2, 2, 3, 2)),
    OracleSpec("conv1d_i8_il2_o6_col2", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i8_il2_o6_col2", "I8", 8, () => I8(), 6, 2, 2, 3, outLanes = 6, inLanes = 2, convOutLanes = 2)),
    OracleSpec("conv1d_i8_o3_l6c3k2", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i8_o3_l6c3k2", "I8", 8, () => I8(), 6, 3, 2, 2, outLanes = 3)),
    OracleSpec("conv1d_i8_parallelN", "conv1d", cfg => runConv1DSInt(cfg, "conv1d_i8_parallelN", "I8", 8, () => I8(), 5, 2, 4, 2, outLanes = 2, parallelN = true)),
    OracleSpec("conv1d_fp8_e4m3_il2_o6_col2", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp8_e4m3_il2_o6_col2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 6, 2, 2, 3, outLanes = 6, inLanes = 2, convOutLanes = 2)),
    OracleSpec("conv1d_fp8_e4m3_o3_l6c3k2", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp8_e4m3_o3_l6c3k2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 6, 3, 2, 2, outLanes = 3)),
    OracleSpec("conv1d_fp8_e4m3_temporal1", "conv1d", cfg => runConv1DFloat(cfg, "conv1d_fp8_e4m3_temporal1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 5, 2, 2, 2, outLanes = 2, temporal = 1)),

    // Conv2DLayer: 9 dtypes base + 6 variations
    OracleSpec("conv2d_i4_base", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i4_base", "I4", 4, () => I4(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_i8_base", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i8_base", "I8", 8, () => I8(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_i16_base", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i16_base", "I16", 16, () => I16(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_u4_base", "conv2d", cfg => runConv2DUInt(cfg, "conv2d_u4_base", "U4", 4, () => U4(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_u8_base", "conv2d", cfg => runConv2DUInt(cfg, "conv2d_u8_base", "U8", 8, () => U8(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_fp4_base", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp4_base", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 4, 4, 2, 2, 2, 4, pool = Seq(-0.5, 0.0, 0.5), biasPool = Seq(0.0, 0.0))),
    OracleSpec("conv2d_fp8_e4m3_base", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp8_e4m3_base", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_fp8_e5m2_base", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp8_e5m2_base", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_bf16_base", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_bf16_base", "BF16", 8, 7, () => BF16(), 4, 4, 2, 2, 2, 4)),
    OracleSpec("conv2d_i8_il2_o2_col2", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i8_il2_o2_col2", "I8", 8, () => I8(), 4, 4, 2, 2, 2, outLanes = 2, inLanes = 2, convOutLanes = 2)),
    OracleSpec("conv2d_i8_k3_parallelN", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i8_k3_parallelN", "I8", 8, () => I8(), 5, 4, 1, 4, 3, outLanes = 3, parallelN = true)),
    OracleSpec("conv2d_i8_temporal1", "conv2d", cfg => runConv2DSInt(cfg, "conv2d_i8_temporal1", "I8", 8, () => I8(), 4, 4, 2, 2, 2, outLanes = 4, temporal = 1)),
    OracleSpec("conv2d_fp8_e4m3_il2_o2_col2", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp8_e4m3_il2_o2_col2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 4, 2, 2, 2, outLanes = 2, inLanes = 2, convOutLanes = 2)),
    OracleSpec("conv2d_fp8_e4m3_k3_parallelN", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp8_e4m3_k3_parallelN", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 5, 4, 1, 4, 3, outLanes = 3, parallelN = true)),
    OracleSpec("conv2d_fp8_e4m3_temporal1", "conv2d", cfg => runConv2DFloat(cfg, "conv2d_fp8_e4m3_temporal1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 4, 2, 2, 2, outLanes = 4, temporal = 1)),

    // BatchNorm1D: 9 dtypes base + 4 variations
    OracleSpec("batchnorm_i4_c2l4", "batchnorm", cfg => runBatchNormSInt(cfg, "batchnorm_i4_c2l4", "I4", 4, () => I4(), 4, 2, 2)),
    OracleSpec("batchnorm_i8_c2l4", "batchnorm", cfg => runBatchNormSInt(cfg, "batchnorm_i8_c2l4", "I8", 8, () => I8(), 4, 2, 3)),
    OracleSpec("batchnorm_i16_c2l4", "batchnorm", cfg => runBatchNormSInt(cfg, "batchnorm_i16_c2l4", "I16", 16, () => I16(), 4, 2, 3)),
    OracleSpec("batchnorm_u4_c2l4", "batchnorm", cfg => runBatchNormUInt(cfg, "batchnorm_u4_c2l4", "U4", 4, () => U4(), 4, 2)),
    OracleSpec("batchnorm_u8_c2l4", "batchnorm", cfg => runBatchNormUInt(cfg, "batchnorm_u8_c2l4", "U8", 8, () => U8(), 4, 2)),
    OracleSpec("batchnorm_fp4_c2l4", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_fp4_c2l4", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 4, 2, Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("batchnorm_fp8_e4m3_c2l4", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_fp8_e4m3_c2l4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 2)),
    OracleSpec("batchnorm_fp8_e5m2_c2l4", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_fp8_e5m2_c2l4", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 4, 2)),
    OracleSpec("batchnorm_bf16_c2l4", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_bf16_c2l4", "BF16", 8, 7, () => BF16(), 4, 2)),
    OracleSpec("batchnorm_i8_c4l6", "batchnorm", cfg => runBatchNormSInt(cfg, "batchnorm_i8_c4l6", "I8", 8, () => I8(), 6, 4, 4)),
    OracleSpec("batchnorm_i8_c3l5", "batchnorm", cfg => runBatchNormSInt(cfg, "batchnorm_i8_c3l5", "I8", 8, () => I8(), 5, 3, 2)),
    OracleSpec("batchnorm_fp8_e4m3_c4l6", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_fp8_e4m3_c4l6", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 6, 4)),
    OracleSpec("batchnorm_fp8_e4m3_c3l5", "batchnorm", cfg => runBatchNormFloat(cfg, "batchnorm_fp8_e4m3_c3l5", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 5, 3)),

    // LayerNorm1D: 4 float dtypes base + 4 float variations + 3 integer unit-variance LUT checks
    OracleSpec("layernorm_fp4_c4l3", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp4_c4l3", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 4, Seq(-1.5, -1.0, 0.0, 1.0, 1.5), Seq(1.0), Seq(0.0, 0.5, -0.5))),
    OracleSpec("layernorm_fp8_e4m3_c4l3", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp8_e4m3_c4l3", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4)),
    OracleSpec("layernorm_fp8_e5m2_c4l3", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp8_e5m2_c4l3", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4)),
    OracleSpec("layernorm_bf16_c4l3", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_bf16_c4l3", "BF16", 8, 7, () => BF16(), 3, 4)),
    OracleSpec("layernorm_fp8_e4m3_c2l4", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp8_e4m3_c2l4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 2)),
    OracleSpec("layernorm_fp8_e4m3_c8l2", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp8_e4m3_c8l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 8)),
    OracleSpec("layernorm_bf16_c2l4", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_bf16_c2l4", "BF16", 8, 7, () => BF16(), 4, 2)),
    OracleSpec("layernorm_bf16_c8l2", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_bf16_c8l2", "BF16", 8, 7, () => BF16(), 2, 8)),
    OracleSpec("layernorm_bf16_c6l2", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_bf16_c6l2", "BF16", 8, 7, () => BF16(), 2, 6)),
    OracleSpec("layernorm_fp8_e4m3_c3l2", "layernorm", cfg => runLayerNormFloat(cfg, "layernorm_fp8_e4m3_c3l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3)),
    OracleSpec("layernorm_i8_c4l3", "layernorm", cfg => runLayerNormIntUnitVar(cfg, "layernorm_i8_c4l3", "I8", 8, true, () => HardType(I8()), 3, 4)),
    OracleSpec("layernorm_i16_c4l3", "layernorm", cfg => runLayerNormIntUnitVar(cfg, "layernorm_i16_c4l3", "I16", 16, true, () => HardType(I16()), 3, 4))
  )
}
