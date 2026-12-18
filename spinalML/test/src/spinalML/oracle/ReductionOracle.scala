// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinalML.dtypes._
import spinalML.ops.{BiasAddOp, CumSumOp}
import spinalML.oracle.OracleHarness._
import spinalML.tensors.Tensor

import scala.util.Random

case class OracleDotComp[T <: Data](dataType: HardType[T], length: Int, lanes: Int) extends Component {
  val io = new Bundle {
    val a = slave(Tensor(dataType, Seq(length), lanes))
    val b = slave(Tensor(dataType, Seq(length), lanes))
    val y = master(Tensor(dataType, Seq(1), 1))
  }
  io.y <> spinalML.ops.dot(io.a, io.b)
}

/** Broadcast/reduction RTL oracle trace generators (BiasAdd, CumSum, Dot). */
object ReductionOracle {

  private val biasAddSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("bias_add_i4_lanes2", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i4_lanes2", "I4", 4, () => I4(), 3, 2, 2, -4, 3)),
    OracleSpec("bias_add_i8_lanes2", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i8_lanes2", "I8", 8, () => I8(), 3, 4, 2, -60, 60)),
    OracleSpec("bias_add_i16_lanes2", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i16_lanes2", "I16", 16, () => I16(), 3, 4, 2, -16000, 16000)),
    OracleSpec("bias_add_u4_lanes2", "bias_add", cfg => runBiasAddUInt(cfg, "bias_add_u4_lanes2", "U4", 4, () => U4(), 3, 2, 2, 7)),
    OracleSpec("bias_add_u8_lanes2", "bias_add", cfg => runBiasAddUInt(cfg, "bias_add_u8_lanes2", "U8", 8, () => U8(), 3, 4, 2, 120)),
    OracleSpec("bias_add_fp4_lanes2", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 2, 2, Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("bias_add_fp8_e4m3_lanes2", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("bias_add_fp8_e5m2_lanes2", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4, 2, Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("bias_add_bf16_lanes2", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_bf16_lanes2", "BF16", 8, 7, () => BF16(), 3, 4, 2, Seq(-8.0, -1.25, 0.0, 1.25, 8.0))),
    OracleSpec("bias_add_i8_lanes1", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i8_lanes1", "I8", 8, () => I8(), 2, 3, 1, -60, 60)),
    OracleSpec("bias_add_i8_lanes4", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i8_lanes4", "I8", 8, () => I8(), 2, 4, 4, -60, 60)),
    OracleSpec("bias_add_i8_wrap_n3_l2", "bias_add", cfg => runBiasAddSInt(cfg, "bias_add_i8_wrap_n3_l2", "I8", 8, () => I8(), 2, 3, 2, -60, 60)),
    OracleSpec("bias_add_fp8_e4m3_lanes1", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3, 1, Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("bias_add_fp8_e4m3_lanes4", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 4, 4, Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("bias_add_fp8_e4m3_wrap_n3_l2", "bias_add", cfg => runBiasAddFloat(cfg, "bias_add_fp8_e4m3_wrap_n3_l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 3, 2, Seq(-4.0, -1.5, 0.0, 1.5, 4.0)))
  )

  private val cumsumSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("cumsum_i4_lanes2", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i4_lanes2", "I4", 4, () => I4(), 3, 4, 2, -2, 2)),
    OracleSpec("cumsum_i8_lanes2", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i8_lanes2", "I8", 8, () => I8(), 4, 4, 2, -30, 30)),
    OracleSpec("cumsum_i16_lanes2", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i16_lanes2", "I16", 16, () => I16(), 4, 4, 2, -8000, 8000)),
    OracleSpec("cumsum_u4_lanes2", "cumsum", cfg => runCumsumUInt(cfg, "cumsum_u4_lanes2", "U4", 4, () => U4(), 3, 4, 2, 5)),
    OracleSpec("cumsum_u8_lanes2", "cumsum", cfg => runCumsumUInt(cfg, "cumsum_u8_lanes2", "U8", 8, () => U8(), 4, 4, 2, 60)),
    OracleSpec("cumsum_fp4_lanes2", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 2, 4, 2, Seq(-1.0, 0.0, 1.0, 1.5))),
    OracleSpec("cumsum_fp8_e4m3_lanes2", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 4, 2, Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0))),
    OracleSpec("cumsum_fp8_e5m2_lanes2", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 4, 4, 2, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("cumsum_bf16_lanes2", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_bf16_lanes2", "BF16", 8, 7, () => BF16(), 4, 4, 2, Seq(-4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0))),
    OracleSpec("cumsum_i8_lanes1", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i8_lanes1", "I8", 8, () => I8(), 3, 3, 1, -30, 30)),
    OracleSpec("cumsum_i8_lanes4", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i8_lanes4", "I8", 8, () => I8(), 3, 8, 4, -30, 30)),
    OracleSpec("cumsum_i8_lanes3_c5", "cumsum", cfg => runCumsumSInt(cfg, "cumsum_i8_lanes3_c5", "I8", 8, () => I8(), 3, 5, 3, -30, 30)),
    OracleSpec("cumsum_fp8_e4m3_lanes1", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 3, 1, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("cumsum_fp8_e4m3_lanes4", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 8, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("cumsum_fp8_e4m3_lanes3_c5", "cumsum", cfg => runCumsumFloat(cfg, "cumsum_fp8_e4m3_lanes3_c5", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 5, 3, Seq(-2.0, -1.0, 0.0, 1.0, 2.0)))
  )

  private val dotSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("dot_i4_lanes2", "dot", cfg => runDotSInt(cfg, "dot_i4_lanes2", "I4", 4, () => I4(), 4, 2, -1, 1)),
    OracleSpec("dot_i8_lanes2", "dot", cfg => runDotSInt(cfg, "dot_i8_lanes2", "I8", 8, () => I8(), 6, 2, -4, 4)),
    OracleSpec("dot_i16_lanes2", "dot", cfg => runDotSInt(cfg, "dot_i16_lanes2", "I16", 16, () => I16(), 6, 2, -60, 60)),
    OracleSpec("dot_u4_lanes2", "dot", cfg => runDotUInt(cfg, "dot_u4_lanes2", "U4", 4, () => U4(), 4, 2, 1)),
    OracleSpec("dot_u8_lanes2", "dot", cfg => runDotUInt(cfg, "dot_u8_lanes2", "U8", 8, () => U8(), 6, 2, 6)),
    OracleSpec("dot_fp4_lanes2", "dot", cfg => runDotFloat(cfg, "dot_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 2, 2, Seq(-1.0, 0.0, 1.0))),
    OracleSpec("dot_fp8_e4m3_lanes2", "dot", cfg => runDotFloat(cfg, "dot_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 6, 2, Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0))),
    OracleSpec("dot_fp8_e5m2_lanes2", "dot", cfg => runDotFloat(cfg, "dot_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 6, 2, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("dot_bf16_lanes2", "dot", cfg => runDotFloat(cfg, "dot_bf16_lanes2", "BF16", 8, 7, () => BF16(), 6, 2, Seq(-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5))),
    OracleSpec("dot_i8_lanes1", "dot", cfg => runDotSInt(cfg, "dot_i8_lanes1", "I8", 8, () => I8(), 4, 1, -4, 4)),
    OracleSpec("dot_i8_lanes4", "dot", cfg => runDotSInt(cfg, "dot_i8_lanes4", "I8", 8, () => I8(), 8, 4, -3, 3)),
    OracleSpec("dot_fp8_e4m3_lanes1", "dot", cfg => runDotFloat(cfg, "dot_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 4, 1, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("dot_fp8_e4m3_lanes4", "dot", cfg => runDotFloat(cfg, "dot_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0)))
  )

  val specs: Seq[OracleSpec] = biasAddSpecs ++ cumsumSpecs ++ dotSpecs

  private def runBiasAdd[T <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T],
    m: Int, n: Int, lanes: Int, aBits: Seq[Long], bBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(caseId).compile(BiasAddOp(dtypeFn(), Seq(m, n), Seq(1, n), lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.reArm #= false
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(seedBase ^ 0x11L)) }
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(seedBase ^ 0x22L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, m * n, lanes, new Random(seedBase ^ 0x33L))
      drvB.join()
      drvA.join()
    }
    writeCaseJson(cfg.outDir, caseId, "bias_add", dtypeName, dtypeName, cfg.seed,
      Map("M" -> m, "N" -> n, "lanes" -> lanes),
      Seq(("a", Seq(m, n), aBits), ("b", Seq(1, n), bBits)),
      Seq(("c", Seq(m, n), cBits)))
  }

  private def runBiasAddSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], m: Int, n: Int, lanes: Int, lo: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBiasAdd(cfg, caseId, dt, fn, m, n, lanes,
      genSIntValues(m * n, bits, lo, hi, Seq(0, -1, 1, lo, hi).take(m * n), rng),
      genSIntValues(n, bits, lo, hi, Seq(0, 1, -1).take(n), rng))
  }

  private def runBiasAddUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], m: Int, n: Int, lanes: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBiasAdd(cfg, caseId, dt, fn, m, n, lanes,
      genUIntValues(m * n, bits, 0, hi, Seq(0, 1, hi).take(m * n), rng),
      genUIntValues(n, bits, 0, hi, Seq(0, 1).take(n), rng))
  }

  private def runBiasAddFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, mBits: Int, fn: () => HardType[FloatML], m: Int, n: Int, lanes: Int, pool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBiasAdd(cfg, caseId, dt, fn, m, n, lanes,
      genFloatFromPool(m * n, e, mBits, Seq(0.0, 1.0, -1.0).take(m * n), pool, rng),
      genFloatFromPool(n, e, mBits, Seq(0.0, 1.0).take(n), pool, rng))
  }

  private def runCumsum[T <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T],
    l: Int, c: Int, lanes: Int, inBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var outBits = Seq.empty[Long]
    simConfig(caseId).compile(CumSumOp(dtypeFn(), Seq(l, c), lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.stream.valid #= false
      dut.io.out.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveLinePaddedTensor(dut.io.in, dut.clockDomain, inBits, l, c, lanes, new Random(seedBase ^ 0x11L)) }
      val chunks = (c + lanes - 1) / lanes
      val outPadded = collectTensor(dut.io.out, dut.clockDomain, l * chunks * lanes, lanes, new Random(seedBase ^ 0x22L))
      drv.join()
      outBits = for (row <- 0 until l; col <- 0 until c) yield outPadded(row * chunks * lanes + col)
    }
    writeCaseJson(cfg.outDir, caseId, "cumsum", dtypeName, dtypeName, cfg.seed,
      Map("L" -> l, "C" -> c, "lanes" -> lanes),
      Seq(("in", Seq(l, c), inBits)),
      Seq(("out", Seq(l, c), outBits)))
  }

  private def runCumsumSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], l: Int, c: Int, lanes: Int, lo: Int, hi: Int): Unit =
    runCumsum(cfg, caseId, dt, fn, l, c, lanes,
      genSIntValues(l * c, bits, lo, hi, Seq(0, -1, 1).take(l * c), new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runCumsumUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], l: Int, c: Int, lanes: Int, hi: Int): Unit =
    runCumsum(cfg, caseId, dt, fn, l, c, lanes,
      genUIntValues(l * c, bits, 0, hi, Seq(0, 1).take(l * c), new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runCumsumFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, mBits: Int, fn: () => HardType[FloatML], l: Int, c: Int, lanes: Int, pool: Seq[Double]): Unit =
    runCumsum(cfg, caseId, dt, fn, l, c, lanes,
      genFloatFromPool(l * c, e, mBits, Seq(0.0, 1.0, -1.0).take(l * c), pool, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runDot[T <: Data](
    cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T],
    length: Int, lanes: Int, aBits: Seq[Long], bBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]
    simConfig(caseId).compile(OracleDotComp(dtypeFn(), length, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, lanes, new Random(seedBase ^ 0x22L)) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, 1, 1, new Random(seedBase ^ 0x33L))
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, caseId, "dot", dtypeName, dtypeName, cfg.seed,
      Map("length" -> length, "lanes" -> lanes),
      Seq(("a", Seq(length), aBits), ("b", Seq(length), bBits)),
      Seq(("y", Seq(1), yBits)))
  }

  private def runDotSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], len: Int, lanes: Int, lo: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runDot(cfg, caseId, dt, fn, len, lanes,
      genSIntValues(len, bits, lo, hi, Seq(1, -1).take(len), rng),
      genSIntValues(len, bits, lo, hi, Seq(-1, 1).take(len), rng))
  }

  private def runDotUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], len: Int, lanes: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runDot(cfg, caseId, dt, fn, len, lanes,
      genUIntValues(len, bits, 0, hi, Seq(0, 1).take(len), rng),
      genUIntValues(len, bits, 0, hi, Seq(1, 1).take(len), rng))
  }

  private def runDotFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, mBits: Int, fn: () => HardType[FloatML], len: Int, lanes: Int, pool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runDot(cfg, caseId, dt, fn, len, lanes,
      genFloatFromPool(len, e, mBits, Seq(1.0, -1.0).take(len), pool, rng),
      genFloatFromPool(len, e, mBits, Seq(1.0, 0.5).take(len), pool, rng))
  }
}
