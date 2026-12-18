// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.dtypes._
import spinalML.ops.{CastOp, RequantizeOp}
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** Quantization and type conversion RTL oracle generators (CastOp, RequantizeOp). */
object QuantCastOracle {

  private val castSpecs: Seq[OracleSpec] = Seq(
    // SInt -> FloatML
    OracleSpec("cast_i4_to_fp8_e4m3_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i4_to_fp8_e4m3_l2", "I4", 4, () => I4(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, -8, 7)),
    OracleSpec("cast_i8_to_fp8_e4m3_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_l2", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, -128, 127)),
    OracleSpec("cast_i8_to_fp8_e4m3_scaled_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_scaled_l2", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, -128, 127, scales = Seq(0.25))),
    OracleSpec("cast_i8_to_fp8_e4m3_perchan_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_perchan_l2", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 2, -64, 64, scales = Seq(0.5, 0.25, 0.125, 1.0))),
    OracleSpec("cast_i8_to_bf16_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_bf16_l2", "I8", 8, () => I8(), "BF16", 8, 7, () => BF16(), 16, 2, -128, 127)),
    OracleSpec("cast_i16_to_bf16_l2", "cast", cfg => runCastSIntToFloat(cfg, "cast_i16_to_bf16_l2", "I16", 16, () => I16(), "BF16", 8, 7, () => BF16(), 16, 2, -32768, 32767)),

    // FloatML -> SInt
    OracleSpec("cast_fp4_to_i4_l2", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp4_to_i4_l2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), "I4", 4, () => I4(), 16, 2, Seq(-3.0, -2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0))),
    OracleSpec("cast_fp8_e4m3_to_i8_l2", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp8_e4m3_to_i8_l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "I8", 8, () => I8(), 16, 2, Seq(-240.0, -128.0, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 127.0, 240.0))),
    OracleSpec("cast_fp8_e5m2_to_i8_l2", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp8_e5m2_to_i8_l2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), "I8", 8, () => I8(), 16, 2, Seq(-256.0, -128.0, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 128.0, 256.0))),
    OracleSpec("cast_bf16_to_i8_l2", "cast", cfg => runCastFloatToSInt(cfg, "cast_bf16_to_i8_l2", "BF16", 8, 7, () => BF16(), "I8", 8, () => I8(), 16, 2, Seq(-300.0, -128.5, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 127.5, 300.0))),
    OracleSpec("cast_bf16_to_i16_l2", "cast", cfg => runCastFloatToSInt(cfg, "cast_bf16_to_i16_l2", "BF16", 8, 7, () => BF16(), "I16", 16, () => I16(), 16, 2, Seq(-40000.0, -32768.0, -12.5, -0.5, 0.0, 0.5, 2.5, 32767.0, 40000.0))),

    // FloatML <-> FloatML (widening & narrowing)
    OracleSpec("cast_fp4_to_fp8_e4m3_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_fp4_to_fp8_e4m3_l2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-3.0, -2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0))),
    OracleSpec("cast_fp8_e4m3_to_bf16_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_fp8_e4m3_to_bf16_l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "BF16", 8, 7, () => BF16(), 16, 2, Seq(-448.0, -16.5, -1.25, 0.0, 0.25, 1.5, 240.0, 448.0))),
    OracleSpec("cast_bf16_to_fp8_e4m3_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_bf16_to_fp8_e4m3_l2", "BF16", 8, 7, () => BF16(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-500.0, -128.0, -3.75, -0.5, 0.0, 0.5, 1.125, 16.5, 500.0))),
    OracleSpec("cast_bf16_to_fp8_e5m2_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_bf16_to_fp8_e5m2_l2", "BF16", 8, 7, () => BF16(), "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(-128.0, -3.75, -0.5, 0.0, 0.5, 1.25, 16.5, 128.0))),
    OracleSpec("cast_bf16_to_fp4_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_bf16_to_fp4_l2", "BF16", 8, 7, () => BF16(), "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-2.5, -2.0, -1.5, -1.25, -1.0, 0.0, 1.0, 1.25, 1.5, 2.0, 2.5))),
    OracleSpec("cast_fp8_e4m3_to_fp4_l2", "cast", cfg => runCastFloatToFloat(cfg, "cast_fp8_e4m3_to_fp4_l2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-2.5, -2.0, -1.5, -1.25, -1.0, 0.0, 1.0, 1.25, 1.5, 2.0, 2.5))),

    // SInt -> SInt (widening & bounded narrowing)
    OracleSpec("cast_i4_to_i8_l2", "cast", cfg => runCastSIntToSInt(cfg, "cast_i4_to_i8_l2", "I4", 4, () => I4(), "I8", () => I8(), 16, 2, -8, 7)),
    OracleSpec("cast_i8_to_i32_l2", "cast", cfg => runCastSIntToSInt(cfg, "cast_i8_to_i32_l2", "I8", 8, () => I8(), "I32", () => I32(), 16, 2, -128, 127)),
    OracleSpec("cast_i16_to_i8_l2", "cast", cfg => runCastSIntToSInt(cfg, "cast_i16_to_i8_l2", "I16", 16, () => I16(), "I8", () => I8(), 16, 2, -128, 127)),

    // Variations on I8 <-> FP8_E4M3
    OracleSpec("cast_i8_to_fp8_e4m3_l1", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_l1", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, -128, 127)),
    OracleSpec("cast_i8_to_fp8_e4m3_l4", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_l4", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, -128, 127)),
    OracleSpec("cast_i8_to_fp8_e4m3_l3_n10", "cast", cfg => runCastSIntToFloat(cfg, "cast_i8_to_fp8_e4m3_l3_n10", "I8", 8, () => I8(), "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, -128, 127)),
    OracleSpec("cast_fp8_e4m3_to_i8_l1", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp8_e4m3_to_i8_l1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "I8", 8, () => I8(), 8, 1, Seq(-240.0, -1.5, 0.0, 1.5, 240.0))),
    OracleSpec("cast_fp8_e4m3_to_i8_l4", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp8_e4m3_to_i8_l4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "I8", 8, () => I8(), 16, 4, Seq(-240.0, -1.5, 0.0, 1.5, 240.0))),
    OracleSpec("cast_fp8_e4m3_to_i8_l3_n10", "cast", cfg => runCastFloatToSInt(cfg, "cast_fp8_e4m3_to_i8_l3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "I8", 8, () => I8(), 10, 3, Seq(-240.0, -1.5, 0.0, 1.5, 240.0)))
  )

  private val requantSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("requantize_i32_to_i8_s8_l2", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i8_s8_l2", "I32", 32, () => I32(), "I8", () => I8(), 16, 2, shift = 8)),
    OracleSpec("requantize_i32_to_i8_s0_l2", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i8_s0_l2", "I32", 32, () => I32(), "I8", () => I8(), 16, 2, shift = 0)),
    OracleSpec("requantize_i32_to_i4_s10_l2", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i4_s10_l2", "I32", 32, () => I32(), "I4", () => I4(), 16, 2, shift = 10)),
    OracleSpec("requantize_i32_to_i16_s4_l2", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i16_s4_l2", "I32", 32, () => I32(), "I16", () => I16(), 16, 2, shift = 4)),
    OracleSpec("requantize_i16_to_i8_s4_l2", "requantize", cfg => runRequant(cfg, "requantize_i16_to_i8_s4_l2", "I16", 16, () => I16(), "I8", () => I8(), 16, 2, shift = 4)),
    OracleSpec("requantize_i8_to_i4_s2_l2", "requantize", cfg => runRequant(cfg, "requantize_i8_to_i4_s2_l2", "I8", 8, () => I8(), "I4", () => I4(), 16, 2, shift = 2)),
    OracleSpec("requantize_i32_to_i8_s6_l1", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i8_s6_l1", "I32", 32, () => I32(), "I8", () => I8(), 8, 1, shift = 6)),
    OracleSpec("requantize_i32_to_i8_s6_l4", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i8_s6_l4", "I32", 32, () => I32(), "I8", () => I8(), 16, 4, shift = 6)),
    OracleSpec("requantize_i32_to_i8_s6_l3_n10", "requantize", cfg => runRequant(cfg, "requantize_i32_to_i8_s6_l3_n10", "I32", 32, () => I32(), "I8", () => I8(), 10, 3, shift = 6))
  )

  val specs: Seq[OracleSpec] = castSpecs ++ requantSpecs

  private def runCastCore[TIn <: Data, TOut <: Data](
    cfg: OracleConfig, cid: String, dtIn: String, dtOut: String,
    fnIn: () => HardType[TIn], fnOut: () => HardType[TOut],
    n: Int, l: Int, aBits: Seq[Long], scales: Seq[Double] = Seq(1.0)
  ): Unit = {
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(cid).compile(CastOp(fnIn(), fnOut(), Seq(n), l, scales = scales)).doSim { d =>
      d.clockDomain.forkStimulus(10)
      d.io.a.stream.valid #= false
      d.io.c.stream.ready #= false
      d.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(d.io.a, d.clockDomain, aBits, l, new Random(seedBase ^ 0x11L)) }
      cBits = collectTensor(d.io.c, d.clockDomain, n, l, new Random(seedBase ^ 0x22L))
      drv.join()
    }
    writeCaseJson(cfg.outDir, cid, "cast", dtIn, dtOut, cfg.seed,
      Map("lanes" -> l, "n" -> n, "scales" -> scales),
      Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runCastSIntToFloat(
    cfg: OracleConfig, cid: String, dtIn: String, bitsIn: Int, fnIn: () => HardType[SInt],
    dtOut: String, eOut: Int, mOut: Int, fnOut: () => HardType[FloatML],
    n: Int, l: Int, lo: Int, hi: Int, scales: Seq[Double] = Seq(1.0)
  ): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = genSIntValues(n, bitsIn, lo, hi, Seq(0, -1, 1, lo, hi, -17, 42).take(n), rng)
    runCastCore(cfg, cid, dtIn, dtOut, fnIn, fnOut, n, l, aBits, scales)
  }

  private def runCastFloatToSInt(
    cfg: OracleConfig, cid: String, dtIn: String, eIn: Int, mIn: Int, fnIn: () => HardType[FloatML],
    dtOut: String, bitsOut: Int, fnOut: () => HardType[SInt],
    n: Int, l: Int, pool: Seq[Double]
  ): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = genFloatFromPool(n, eIn, mIn, pool.take(n min 8), pool, rng)
    runCastCore(cfg, cid, dtIn, dtOut, fnIn, fnOut, n, l, aBits)
  }

  private def runCastFloatToFloat(
    cfg: OracleConfig, cid: String, dtIn: String, eIn: Int, mIn: Int, fnIn: () => HardType[FloatML],
    dtOut: String, eOut: Int, mOut: Int, fnOut: () => HardType[FloatML],
    n: Int, l: Int, pool: Seq[Double]
  ): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = genFloatFromPool(n, eIn, mIn, pool.take(n min 8), pool, rng)
    runCastCore(cfg, cid, dtIn, dtOut, fnIn, fnOut, n, l, aBits)
  }

  private def runCastSIntToSInt(
    cfg: OracleConfig, cid: String, dtIn: String, bitsIn: Int, fnIn: () => HardType[SInt],
    dtOut: String, fnOut: () => HardType[SInt],
    n: Int, l: Int, lo: Int, hi: Int
  ): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = genSIntValues(n, bitsIn, lo, hi, Seq(0, -1, 1, lo, hi).take(n), rng)
    runCastCore(cfg, cid, dtIn, dtOut, fnIn, fnOut, n, l, aBits)
  }

  private def runRequant(
    cfg: OracleConfig, cid: String, dtIn: String, bitsIn: Int, fnIn: () => HardType[SInt],
    dtOut: String, fnOut: () => HardType[SInt],
    n: Int, l: Int, shift: Int
  ): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val unit = 1 << (shift min 20)
    val half = if (shift > 0) unit >> 1 else 0
    val ties = if (shift > 0) Seq(0, -1, 1, half, -half, unit + half, -(unit + half), 2 * unit + half, -(2 * unit + half))
               else Seq(0, -1, 1, -128, 127, -300, 300)
    val maxMag = ((1L << (bitsIn - 1)) - 1L) min (512L * unit)
    val span = (2 * maxMag + 1).toInt
    val aBits = (ties ++ Seq.fill((n - ties.length) max 0)(rng.nextInt(span) - maxMag.toInt))
      .take(n)
      .map(encodeSIntBits(_, bitsIn))
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(cid).compile(RequantizeOp(fnIn(), fnOut(), Seq(n), l, shift)).doSim { d =>
      d.clockDomain.forkStimulus(10)
      d.io.a.stream.valid #= false
      d.io.c.stream.ready #= false
      d.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(d.io.a, d.clockDomain, aBits, l, new Random(seedBase ^ 0x11L)) }
      cBits = collectTensor(d.io.c, d.clockDomain, n, l, new Random(seedBase ^ 0x22L))
      drv.join()
    }
    writeCaseJson(cfg.outDir, cid, "requantize", dtIn, dtOut, cfg.seed,
      Map("lanes" -> l, "n" -> n, "shift" -> shift),
      Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }
}
