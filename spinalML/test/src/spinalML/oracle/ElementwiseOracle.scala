// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.activations.ReLUOp
import spinalML.dtypes._
import spinalML.ops.AddOp
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** Elementwise RTL oracle trace generators (ReLU, Add) across full dtype matrix + geometric variations. */
object ElementwiseOracle {

  private def genSIntValues(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeSIntBits(v, bits))
  }

  private def genUIntValues(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeUIntBits(v, bits))
  }

  private def genFloatValues(n: Int, expBits: Int, mantBits: Int, fixed: Seq[Double], scale: Double, rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)((rng.nextDouble() * 2.0 - 1.0) * scale)
    vals.take(n).map(v => encodeFloatBits(expBits, mantBits, v))
  }

  private def genFloatFromPool(n: Int, expBits: Int, mantBits: Int, fixed: Seq[Double], pool: Seq[Double], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(pool(rng.nextInt(pool.length)))
    vals.take(n).map(v => encodeFloatBits(expBits, mantBits, v))
  }

  val specs: Seq[OracleSpec] = Seq(
    // ReLU: full dtype matrix (lanes=2, len=16)
    OracleSpec("relu_i4_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i4_lanes2", "I4", 4, () => I4(), 16, 2, -8, 7, Seq(0, -1, 1, -8, 7, -3, 5, -7))),
    OracleSpec("relu_i8_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes2", "I8", 8, () => I8(), 16, 2, -128, 127, Seq(0, -1, 1, -128, 127, -42, 42, -17))),
    OracleSpec("relu_i16_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i16_lanes2", "I16", 16, () => I16(), 16, 2, -32768, 32767, Seq(0, -1, 1, -32768, 32767, -1024, 2048, -17))),
    OracleSpec("relu_u4_lanes2", "relu", cfg => runReluUInt(cfg, "relu_u4_lanes2", "U4", 4, () => U4(), 16, 2, 0, 15, Seq(0, 1, 7, 8, 15))),
    OracleSpec("relu_u8_lanes2", "relu", cfg => runReluUInt(cfg, "relu_u8_lanes2", "U8", 8, () => U8(), 16, 2, 0, 255, Seq(0, 1, 127, 128, 255))),
    OracleSpec("relu_fp4_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 2.0, -3.0), 3.0)),
    OracleSpec("relu_fp8_e4m3_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -240.0, 448.0), 16.0)),
    OracleSpec("relu_fp8_e5m2_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.5, -0.5, -128.0, 128.0), 16.0)),
    OracleSpec("relu_bf16_lanes2", "relu", cfg => runReluFloat(cfg, "relu_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -127.5, 127.5), 8.0)),

    // ReLU: geometric variations on I8 & FP8_E4M3
    OracleSpec("relu_i8_lanes1", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes1", "I8", 8, () => I8(), 8, 1, -128, 127, Seq(0, -1, 1, -128, 127))),
    OracleSpec("relu_i8_lanes4", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes4", "I8", 8, () => I8(), 16, 4, -128, 127, Seq(0, -1, 1, -128, 127, -50))),
    OracleSpec("relu_i8_lanes3_n10", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -128, 127, Seq(0, -1, 1, -128, 127, -19))),
    OracleSpec("relu_fp8_e4m3_lanes1", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, -0.0, 1.0, -2.5), 12.0)),
    OracleSpec("relu_fp8_e4m3_lanes4", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, -0.0, 1.0, -2.5, 4.0, -8.0), 12.0)),
    OracleSpec("relu_fp8_e4m3_lanes3_n10", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, -0.0, 1.0, -2.5, -16.0), 12.0)),

    // Add: full dtype matrix (lanes=2, len=16, bounded inputs to avoid wrap ambiguity)
    OracleSpec("add_i4_lanes2", "add", cfg => runAddSInt(cfg, "add_i4_lanes2", "I4", 4, () => I4(), 16, 2, -4, 3, Seq(0, -1, 1, -4, 3), Seq(0, 1, -1, -4, 3))),
    OracleSpec("add_i8_lanes2", "add", cfg => runAddSInt(cfg, "add_i8_lanes2", "I8", 8, () => I8(), 16, 2, -60, 60, Seq(0, -1, 1, -60, 60, 15, -32, 40), Seq(0, 1, -1, -60, 60, -15, 32, -40))),
    OracleSpec("add_i16_lanes2", "add", cfg => runAddSInt(cfg, "add_i16_lanes2", "I16", 16, () => I16(), 16, 2, -16000, 16000, Seq(0, -1, 1, -16000, 16000, 1234, -5678), Seq(0, 1, -1, -16000, 16000, -1234, 5678))),
    OracleSpec("add_u4_lanes2", "add", cfg => runAddUInt(cfg, "add_u4_lanes2", "U4", 4, () => U4(), 16, 2, 0, 7, Seq(0, 1, 3, 7), Seq(0, 2, 4, 7))),
    OracleSpec("add_u8_lanes2", "add", cfg => runAddUInt(cfg, "add_u8_lanes2", "U8", 8, () => U8(), 16, 2, 0, 120, Seq(0, 1, 64, 120), Seq(0, 15, 64, 120))),
    OracleSpec("add_fp4_lanes2", "add", cfg => runAddFloat(cfg, "add_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 1.5, -1.5), Seq(0.0, 1.0, -1.0, 1.0, 1.5, -1.5), Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("add_fp8_e4m3_lanes2", "add", cfg => runAddFloat(cfg, "add_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 10.0, -16.0), Seq(0.0, 1.0, 2.5, -1.5, -10.0, 3.0), Seq(-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("add_fp8_e5m2_lanes2", "add", cfg => runAddFloat(cfg, "add_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 8.0, -16.0), Seq(0.0, 1.0, 2.5, -1.5, -8.0, 4.0), Seq(-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("add_bf16_lanes2", "add", cfg => runAddFloat(cfg, "add_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 10.5, -20.25, 100.0, -0.125), Seq(0.0, 1.0, -1.0, 0.5, 20.25, 20.25, -100.0, 0.375), Seq(-8.0, -3.5, -1.25, 0.0, 0.5, 2.25, 6.5))),

    // Add: geometric variations on I8 & FP8_E4M3
    OracleSpec("add_i8_lanes1", "add", cfg => runAddSInt(cfg, "add_i8_lanes1", "I8", 8, () => I8(), 8, 1, -60, 60, Seq(0, -60, 60), Seq(0, 60, -30))),
    OracleSpec("add_i8_lanes4", "add", cfg => runAddSInt(cfg, "add_i8_lanes4", "I8", 8, () => I8(), 16, 4, -60, 60, Seq(0, -60, 60, 12), Seq(0, 60, -30, -12))),
    OracleSpec("add_i8_lanes3_n10", "add", cfg => runAddSInt(cfg, "add_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -60, 60, Seq(0, -60, 60, 7), Seq(0, 60, -30, 8))),
    OracleSpec("add_fp8_e4m3_lanes1", "add", cfg => runAddFloat(cfg, "add_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("add_fp8_e4m3_lanes4", "add", cfg => runAddFloat(cfg, "add_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, 1.5, -2.5, 4.0), Seq(0.0, 2.5, 1.5, -2.0), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("add_fp8_e4m3_lanes3_n10", "add", cfg => runAddFloat(cfg, "add_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0)))
  )

  private def runRelu[T <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T],
    n: Int, lanes: Int, xBits: Seq[Long]
  ): Unit = {
    val shape = Seq(n)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]
    simConfig(caseId).compile(ReLUOp(dtypeFn(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, lanes, new Random(seedBase ^ 0x11L)) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, n, lanes, new Random(seedBase ^ 0x22L))
      drv.join()
    }
    writeCaseJson(cfg.outDir, caseId, "relu", dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("x", shape, xBits)), Seq(("y", shape, yBits)))
  }

  private def runReluSInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[SInt],
    n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val xBits = genSIntValues(n, bits, lo, hi, fixed, rng)
    runRelu(cfg, caseId, dtypeName, dtypeFn, n, lanes, xBits)
  }

  private def runReluUInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[UInt],
    n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val xBits = genUIntValues(n, bits, lo, hi, fixed, rng)
    runRelu(cfg, caseId, dtypeName, dtypeFn, n, lanes, xBits)
  }

  private def runReluFloat(
    cfg: OracleConfig, caseId: String, dtypeName: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    n: Int, lanes: Int, fixed: Seq[Double], scale: Double
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val xBits = genFloatValues(n, expBits, mantBits, fixed, scale, rng)
    runRelu(cfg, caseId, dtypeName, dtypeFn, n, lanes, xBits)
  }

  private def runAdd[T <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T],
    n: Int, lanes: Int, aBits: Seq[Long], bBits: Seq[Long]
  ): Unit = {
    val shape = Seq(n)
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(caseId).compile(AddOp(dtypeFn(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, lanes, new Random(seedBase ^ 0x22L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, n, lanes, new Random(seedBase ^ 0x33L))
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, caseId, "add", dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("a", shape, aBits), ("b", shape, bBits)), Seq(("c", shape, cBits)))
  }

  private def runAddSInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[SInt],
    n: Int, lanes: Int, lo: Int, hi: Int, fixedA: Seq[Int], fixedB: Seq[Int]
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val aBits = genSIntValues(n, bits, lo, hi, fixedA, rng)
    val bBits = genSIntValues(n, bits, lo, hi, fixedB, rng)
    runAdd(cfg, caseId, dtypeName, dtypeFn, n, lanes, aBits, bBits)
  }

  private def runAddUInt(
    cfg: OracleConfig, caseId: String, dtypeName: String, bits: Int, dtypeFn: () => HardType[UInt],
    n: Int, lanes: Int, lo: Int, hi: Int, fixedA: Seq[Int], fixedB: Seq[Int]
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val aBits = genUIntValues(n, bits, lo, hi, fixedA, rng)
    val bBits = genUIntValues(n, bits, lo, hi, fixedB, rng)
    runAdd(cfg, caseId, dtypeName, dtypeFn, n, lanes, aBits, bBits)
  }

  private def runAddFloat(
    cfg: OracleConfig, caseId: String, dtypeName: String, expBits: Int, mantBits: Int, dtypeFn: () => HardType[FloatML],
    n: Int, lanes: Int, fixedA: Seq[Double], fixedB: Seq[Double], pool: Seq[Double]
  ): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val aBits = genFloatFromPool(n, expBits, mantBits, fixedA, pool, rng)
    val bBits = genFloatFromPool(n, expBits, mantBits, fixedB, pool, rng)
    runAdd(cfg, caseId, dtypeName, dtypeFn, n, lanes, aBits, bBits)
  }
}
