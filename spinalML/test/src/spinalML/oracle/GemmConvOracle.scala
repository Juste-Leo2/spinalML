// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.dtypes._
import spinalML.layers.LinearLayer
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** GEMM/Linear RTL oracle trace generators across full dtype matrix + geometric variations. */
object GemmConvOracle {

  val specs: Seq[OracleSpec] = Seq(
    // Linear: full dtype matrix (M=3, K=4, N=2, lanes=2)
    OracleSpec("linear_i4_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i4_m3k4n2", "I4", 4, () => I4(), 3, 4, 2, 2)),
    OracleSpec("linear_i8_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i8_m3k4n2", "I8", 8, () => I8(), 3, 4, 2, 2)),
    OracleSpec("linear_i16_m3k4n2", "linear", cfg => runLinearSInt(cfg, "linear_i16_m3k4n2", "I16", 16, () => I16(), 3, 4, 2, 2)),
    OracleSpec("linear_u4_m3k4n2", "linear", cfg => runLinearUInt(cfg, "linear_u4_m3k4n2", "U4", 4, () => U4(), 3, 4, 2, 2)),
    OracleSpec("linear_u8_m3k4n2", "linear", cfg => runLinearUInt(cfg, "linear_u8_m3k4n2", "U8", 8, () => U8(), 3, 4, 2, 2)),
    OracleSpec("linear_fp4_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp4_m3k4n2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 4, 2, 2, pool = Seq(-1.0, 0.0, 1.0), biasPool = Seq(0.0, 0.0))),
    OracleSpec("linear_fp8_e4m3_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_m3k4n2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2)),
    OracleSpec("linear_fp8_e5m2_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e5m2_m3k4n2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4, 2, 2)),
    OracleSpec("linear_bf16_m3k4n2", "linear", cfg => runLinearFloat(cfg, "linear_bf16_m3k4n2", "BF16", 8, 7, () => BF16(), 3, 4, 2, 2)),

    // Linear: variations on I8 & FP8_E4M3 (lanes=1,4,3 non-aligned K=5, parallelN, temporal)
    OracleSpec("linear_i8_lanes1", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes1", "I8", 8, () => I8(), 2, 3, 2, 1)),
    OracleSpec("linear_i8_lanes4", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes4", "I8", 8, () => I8(), 2, 8, 2, 4)),
    OracleSpec("linear_i8_lanes3_k5", "linear", cfg => runLinearSInt(cfg, "linear_i8_lanes3_k5", "I8", 8, () => I8(), 2, 5, 3, 3)),
    OracleSpec("linear_i8_parallelN", "linear", cfg => runLinearSInt(cfg, "linear_i8_parallelN", "I8", 8, () => I8(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("linear_i8_temporal1", "linear", cfg => runLinearSInt(cfg, "linear_i8_temporal1", "I8", 8, () => I8(), 3, 4, 2, 2, temporal = 1)),

    OracleSpec("linear_fp8_e4m3_lanes1", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3, 2, 1)),
    OracleSpec("linear_fp8_e4m3_lanes4", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 8, 2, 4)),
    OracleSpec("linear_fp8_e4m3_lanes3_k5", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_lanes3_k5", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 5, 3, 3)),
    OracleSpec("linear_fp8_e4m3_parallelN", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_parallelN", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 4, 2, parallelN = true)),
    OracleSpec("linear_fp8_e4m3_temporal1", "linear", cfg => runLinearFloat(cfg, "linear_fp8_e4m3_temporal1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2, temporal = 1))
  )

  private def transposeRowMajor(flat: Seq[Long], rows: Int, cols: Int): Seq[Long] =
    for (c <- 0 until cols; r <- 0 until rows) yield flat(r * cols + c)

  private def runLinearCore[T <: Data, TAcc <: Data](
    cfg: OracleConfig,
    caseId: String,
    dtypeName: String,
    accDtypeName: String,
    dtypeFn: () => HardType[T],
    accFn: () => HardType[TAcc],
    m: Int,
    k: Int,
    n: Int,
    lanes: Int,
    aBits: Seq[Long],
    wBits: Seq[Long],
    bBits: Seq[Long],
    parallelN: Boolean,
    temporal: Int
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
        drvW.join()
        drvB.join()
        drvA.join()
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
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val minV = -(1 << (bits - 1))
    val maxV = (1 << (bits - 1)) - 1
    val span = (maxV - minV + 1) min 1024
    val base = minV max -512
    val aFixed = Seq(1, -2, maxV, minV, 0, -1).take(m * k)
    val wFixed = Seq(2, -1, 0, maxV, minV, 1).take(k * n)
    val aBits = (aFixed ++ Seq.fill((m * k - aFixed.length) max 0)(base + rng.nextInt(span))).map(encodeSIntBits(_, bits))
    val wBits = (wFixed ++ Seq.fill((k * n - wFixed.length) max 0)(base + rng.nextInt(span))).map(encodeSIntBits(_, bits))
    val bBits = Seq.fill(n)(rng.nextInt(201) - 100).map(encodeSIntBits(_, 32))
    runLinearCore(cfg, caseId, dtypeName, "I32", dtypeFn, () => I32(), m, k, n, lanes, aBits, wBits, bBits, parallelN, temporal)
  }

  private def runLinearUInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[UInt],
    m: Int, k: Int, n: Int, lanes: Int
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val maxV = (1 << bits) - 1
    val aFixed = Seq(0, 1, maxV, 2).take(m * k)
    val wFixed = Seq(1, 0, maxV, 3).take(k * n)
    val aBits = (aFixed ++ Seq.fill((m * k - aFixed.length) max 0)(rng.nextInt(maxV + 1))).map(encodeUIntBits(_, bits))
    val wBits = (wFixed ++ Seq.fill((k * n - wFixed.length) max 0)(rng.nextInt(maxV + 1))).map(encodeUIntBits(_, bits))
    val bBits = Seq.fill(n)(rng.nextInt(100)).map(encodeUIntBits(_, 32))
    runLinearCore(cfg, caseId, dtypeName, "U32", dtypeFn, () => UInt(32 bits), m, k, n, lanes, aBits, wBits, bBits, parallelN = false, temporal = 0)
  }

  private def runLinearFloat(
    cfg: OracleConfig, caseId: String, dtypeName: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    m: Int, k: Int, n: Int, lanes: Int, parallelN: Boolean = false, temporal: Int = 0,
    pool: Seq[Double] = Seq(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    biasPool: Seq[Double] = Seq(-1.25, -0.5, 0.0, 0.5, 1.25)
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val aBits = Seq.fill(m * k)(pool(rng.nextInt(pool.length))).map(encodeFloatBits(expBits, mantBits, _))
    val wBits = Seq.fill(k * n)(pool(rng.nextInt(pool.length))).map(encodeFloatBits(expBits, mantBits, _))
    val bBits = Seq.fill(n)(biasPool(rng.nextInt(biasPool.length))).map(encodeFloatBits(expBits, mantBits, _))
    runLinearCore(cfg, caseId, dtypeName, dtypeName, dtypeFn, dtypeFn, m, k, n, lanes, aBits, wBits, bBits, parallelN, temporal)
  }
}
