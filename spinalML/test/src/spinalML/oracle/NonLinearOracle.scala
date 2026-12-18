// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.activations.{LeakyReLUOp, SigmoidOp, Softmax1D, TanhOp}
import spinalML.dtypes._
import spinalML.ops.{DivOp, ExpOp, LogOp, ReciprocalOp, RsqrtOp, SqrtOp}
import spinalML.oracle.OracleHarness._
import spinalML.tensors.Tensor

import scala.util.Random

/** Non-linear activations, PWL/algebraic transcendentals, and division RTL oracle generators. */
object NonLinearOracle {

  private def genNonZeroSInt(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0) {
      var v = lo + rng.nextInt(hi - lo + 1)
      if (v == 0) v = 1
      v
    }
    vals.take(n).map(v => encodeSIntBits(v, bits))
  }

  private def genNonZeroUInt(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeUIntBits(v, bits))
  }

  private val leakyReluSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("leaky_relu_i4_lanes2", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i4_lanes2", "I4", 4, () => I4(), 16, 2, -8, 7)),
    OracleSpec("leaky_relu_i8_lanes2", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i8_lanes2", "I8", 8, () => I8(), 16, 2, -128, 127)),
    OracleSpec("leaky_relu_i16_lanes2", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i16_lanes2", "I16", 16, () => I16(), 16, 2, -32768, 32767)),
    OracleSpec("leaky_relu_u4_lanes2", "leaky_relu", cfg => runLeakyUInt(cfg, "leaky_relu_u4_lanes2", "U4", 4, () => U4(), 16, 2, 15)),
    OracleSpec("leaky_relu_u8_lanes2", "leaky_relu", cfg => runLeakyUInt(cfg, "leaky_relu_u8_lanes2", "U8", 8, () => U8(), 16, 2, 255)),
    OracleSpec("leaky_relu_fp4_lanes2", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, -2.0, -1.5, 1.5, 3.0), Seq(-2.0, -1.5, 0.0, 1.0, 2.0))),
    OracleSpec("leaky_relu_fp8_e4m3_lanes2", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, -4.0, -0.25, 2.5, -16.0), Seq(-8.0, -2.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("leaky_relu_fp8_e5m2_lanes2", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, -4.0, -1.0, 2.5), Seq(-8.0, -2.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("leaky_relu_bf16_lanes2", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, -4.0, -0.25, 12.5, -100.0), Seq(-16.0, -2.5, -0.5, 0.0, 1.0, 8.0))),
    OracleSpec("leaky_relu_i8_lanes1", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i8_lanes1", "I8", 8, () => I8(), 8, 1, -128, 127)),
    OracleSpec("leaky_relu_i8_lanes4", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i8_lanes4", "I8", 8, () => I8(), 16, 4, -128, 127)),
    OracleSpec("leaky_relu_i8_lanes3_n10", "leaky_relu", cfg => runLeakySInt(cfg, "leaky_relu_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -128, 127)),
    OracleSpec("leaky_relu_fp8_e4m3_lanes1", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, -4.0, 2.0), Seq(-8.0, -2.0, 0.0, 1.0, 4.0))),
    OracleSpec("leaky_relu_fp8_e4m3_lanes4", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, -4.0, 2.0), Seq(-8.0, -2.0, 0.0, 1.0, 4.0))),
    OracleSpec("leaky_relu_fp8_e4m3_lanes3_n10", "leaky_relu", cfg => runLeakyFloat(cfg, "leaky_relu_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, -4.0, 2.0), Seq(-8.0, -2.0, 0.0, 1.0, 4.0)))
  )

  private val divSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("div_i4_lanes2", "div", cfg => runDivSInt(cfg, "div_i4_lanes2", "I4", 4, () => I4(), 16, 2, -7, 7)),
    OracleSpec("div_i8_lanes2", "div", cfg => runDivSInt(cfg, "div_i8_lanes2", "I8", 8, () => I8(), 16, 2, -127, 127)),
    OracleSpec("div_i16_lanes2", "div", cfg => runDivSInt(cfg, "div_i16_lanes2", "I16", 16, () => I16(), 16, 2, -32767, 32767)),
    OracleSpec("div_u4_lanes2", "div", cfg => runDivUInt(cfg, "div_u4_lanes2", "U4", 4, () => U4(), 16, 2, 15)),
    OracleSpec("div_u8_lanes2", "div", cfg => runDivUInt(cfg, "div_u8_lanes2", "U8", 8, () => U8(), 16, 2, 255)),
    OracleSpec("div_fp4_lanes2", "div", cfg => runDivFloat(cfg, "div_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0), Seq(-2.0, -1.0, 1.0, 2.0))),
    OracleSpec("div_fp8_e4m3_lanes2", "div", cfg => runDivFloat(cfg, "div_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-8.0, -3.0, -1.5, 0.0, 1.5, 3.0, 8.0), Seq(-4.0, -2.0, -1.0, 1.0, 2.0, 4.0))),
    OracleSpec("div_fp8_e5m2_lanes2", "div", cfg => runDivFloat(cfg, "div_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(-8.0, -3.0, -1.5, 0.0, 1.5, 3.0, 8.0), Seq(-4.0, -2.0, -1.0, 1.0, 2.0, 4.0))),
    OracleSpec("div_bf16_lanes2", "div", cfg => runDivFloat(cfg, "div_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(-12.0, -3.5, -1.0, 0.0, 1.0, 3.5, 12.0), Seq(-4.0, -2.0, -0.5, 0.5, 2.0, 4.0))),
    OracleSpec("div_i8_lanes1", "div", cfg => runDivSInt(cfg, "div_i8_lanes1", "I8", 8, () => I8(), 8, 1, -127, 127)),
    OracleSpec("div_i8_lanes4", "div", cfg => runDivSInt(cfg, "div_i8_lanes4", "I8", 8, () => I8(), 16, 4, -127, 127)),
    OracleSpec("div_i8_lanes3_n10", "div", cfg => runDivSInt(cfg, "div_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -127, 127)),
    OracleSpec("div_fp8_e4m3_lanes1", "div", cfg => runDivFloat(cfg, "div_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(-6.0, -2.0, 0.0, 2.0, 6.0), Seq(-2.0, 1.0, 2.0, 4.0))),
    OracleSpec("div_fp8_e4m3_lanes4", "div", cfg => runDivFloat(cfg, "div_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(-6.0, -2.0, 0.0, 2.0, 6.0), Seq(-2.0, 1.0, 2.0, 4.0))),
    OracleSpec("div_fp8_e4m3_lanes3_n10", "div", cfg => runDivFloat(cfg, "div_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(-6.0, -2.0, 0.0, 2.0, 6.0), Seq(-2.0, 1.0, 2.0, 4.0)))
  )

  private def unaryFloatFamily(op: String, pool: Seq[Double], fixed: Seq[Double], includeInt: Seq[String], fp4Pool: Option[Seq[Double]] = None): Seq[OracleSpec] = {
    val p4 = fp4Pool.getOrElse(pool.filter(v => v.abs >= 1.0 && v.abs <= 2.0))
    val f4 = fp4Pool.getOrElse(fixed.filter(v => v.abs >= 1.0 && v.abs <= 2.0))
    val fpSpecs = Seq(
      OracleSpec(s"${op}_fp4_lanes2", op, cfg => runUnaryFloat(cfg, s"${op}_fp4_lanes2", op, "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, f4, p4)),
      OracleSpec(s"${op}_fp8_e4m3_lanes2", op, cfg => runUnaryFloat(cfg, s"${op}_fp8_e4m3_lanes2", op, "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, fixed, pool)),
      OracleSpec(s"${op}_fp8_e5m2_lanes2", op, cfg => runUnaryFloat(cfg, s"${op}_fp8_e5m2_lanes2", op, "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, fixed, pool)),
      OracleSpec(s"${op}_bf16_lanes2", op, cfg => runUnaryFloat(cfg, s"${op}_bf16_lanes2", op, "BF16", 8, 7, () => BF16(), 16, 2, fixed, pool)),
      OracleSpec(s"${op}_fp8_e4m3_lanes1", op, cfg => runUnaryFloat(cfg, s"${op}_fp8_e4m3_lanes1", op, "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, fixed.take(4), pool)),
      OracleSpec(s"${op}_fp8_e4m3_lanes4", op, cfg => runUnaryFloat(cfg, s"${op}_fp8_e4m3_lanes4", op, "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, fixed.take(4), pool)),
      OracleSpec(s"${op}_bf16_lanes4", op, cfg => runUnaryFloat(cfg, s"${op}_bf16_lanes4", op, "BF16", 8, 7, () => BF16(), 16, 4, fixed.take(4), pool))
    )
    val intSpecs = includeInt.map {
      case "I8"  => OracleSpec(s"${op}_i8_lanes2", op, cfg => runUnarySInt(cfg, s"${op}_i8_lanes2", op, "I8", 8, () => I8(), 16, 2))
      case "U8"  => OracleSpec(s"${op}_u8_lanes2", op, cfg => runUnaryUInt(cfg, s"${op}_u8_lanes2", op, "U8", 8, () => U8(), 16, 2))
      case "I16" => OracleSpec(s"${op}_i16_lanes2", op, cfg => runUnarySInt(cfg, s"${op}_i16_lanes2", op, "I16", 16, () => I16(), 16, 2))
    }
    fpSpecs ++ intSpecs
  }

  private val expSpecs = unaryFloatFamily("exp", Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0), Seq(0.0, -1.0, 1.0, 2.0), Seq("I8", "U8"), Some(Seq(-1.0, 0.0, 1.0)))
  private val logSpecs = unaryFloatFamily("log", Seq(0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0), Seq(0.5, 1.0, 2.0, 4.0), Seq("U8"), Some(Seq(1.0, 1.5, 2.0, 3.0)))
  private val sqrtSpecs = unaryFloatFamily("sqrt", Seq(0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 9.0, 16.0), Seq(0.25, 1.0, 4.0, 9.0), Seq("U8", "I16"), Some(Seq(1.0, 1.5, 2.0, 3.0)))
  private val rsqrtSpecs = unaryFloatFamily("rsqrt", Seq(0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 9.0, 16.0), Seq(0.25, 1.0, 4.0, 9.0), Seq("U8"), Some(Seq(1.0, 1.5, 2.0, 3.0)))
  private val recipSpecs = unaryFloatFamily("reciprocal", Seq(-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0), Seq(-2.0, -1.0, 1.0, 2.0), Seq("I8", "U8"), Some(Seq(-2.0, -1.5, -1.0, 1.0, 1.5, 2.0)))

  private val sigmoidSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("sigmoid_fp4_lanes2", "sigmoid", cfg => runActFloat(cfg, "sigmoid_fp4_lanes2", "sigmoid", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("sigmoid_fp8_e4m3_lanes2", "sigmoid", cfg => runActFloat(cfg, "sigmoid_fp8_e4m3_lanes2", "sigmoid", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0))),
    OracleSpec("sigmoid_fp8_e5m2_lanes2", "sigmoid", cfg => runActFloat(cfg, "sigmoid_fp8_e5m2_lanes2", "sigmoid", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0))),
    OracleSpec("sigmoid_bf16_lanes2", "sigmoid", cfg => runActFloat(cfg, "sigmoid_bf16_lanes2", "sigmoid", "BF16", 8, 7, () => BF16(), 16, 2, Seq(-4.0, -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 4.0))),
    OracleSpec("sigmoid_i8_lanes2", "sigmoid", cfg => runActQuantInt(cfg, "sigmoid_i8_lanes2", "sigmoid", "I8", 8, true, () => I8(), 16, 2)),
    OracleSpec("sigmoid_u8_lanes2", "sigmoid", cfg => runActQuantInt(cfg, "sigmoid_u8_lanes2", "sigmoid", "U8", 8, false, () => U8(), 16, 2)),
    OracleSpec("sigmoid_i8_lanes1", "sigmoid", cfg => runActQuantInt(cfg, "sigmoid_i8_lanes1", "sigmoid", "I8", 8, true, () => I8(), 8, 1)),
    OracleSpec("sigmoid_i8_lanes4", "sigmoid", cfg => runActQuantInt(cfg, "sigmoid_i8_lanes4", "sigmoid", "I8", 8, true, () => I8(), 16, 4)),
    OracleSpec("sigmoid_fp8_e4m3_lanes1", "sigmoid", cfg => runActFloat(cfg, "sigmoid_fp8_e4m3_lanes1", "sigmoid", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("sigmoid_fp8_e4m3_lanes4", "sigmoid", cfg => runActFloat(cfg, "sigmoid_fp8_e4m3_lanes4", "sigmoid", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("sigmoid_bf16_lanes4", "sigmoid", cfg => runActFloat(cfg, "sigmoid_bf16_lanes4", "sigmoid", "BF16", 8, 7, () => BF16(), 16, 4, Seq(-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)))
  )

  private val tanhSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("tanh_fp4_lanes2", "tanh", cfg => runActFloat(cfg, "tanh_fp4_lanes2", "tanh", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("tanh_fp8_e4m3_lanes2", "tanh", cfg => runActFloat(cfg, "tanh_fp8_e4m3_lanes2", "tanh", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0))),
    OracleSpec("tanh_fp8_e5m2_lanes2", "tanh", cfg => runActFloat(cfg, "tanh_fp8_e5m2_lanes2", "tanh", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("tanh_bf16_lanes2", "tanh", cfg => runActFloat(cfg, "tanh_bf16_lanes2", "tanh", "BF16", 8, 7, () => BF16(), 16, 2, Seq(-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0))),
    OracleSpec("tanh_i8_lanes2", "tanh", cfg => runActQuantInt(cfg, "tanh_i8_lanes2", "tanh", "I8", 8, true, () => I8(), 16, 2)),
    OracleSpec("tanh_u8_lanes2", "tanh", cfg => runActQuantInt(cfg, "tanh_u8_lanes2", "tanh", "U8", 8, false, () => U8(), 16, 2)),
    OracleSpec("tanh_i8_lanes1", "tanh", cfg => runActQuantInt(cfg, "tanh_i8_lanes1", "tanh", "I8", 8, true, () => I8(), 8, 1)),
    OracleSpec("tanh_i8_lanes4", "tanh", cfg => runActQuantInt(cfg, "tanh_i8_lanes4", "tanh", "I8", 8, true, () => I8(), 16, 4)),
    OracleSpec("tanh_fp8_e4m3_lanes1", "tanh", cfg => runActFloat(cfg, "tanh_fp8_e4m3_lanes1", "tanh", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("tanh_fp8_e4m3_lanes4", "tanh", cfg => runActFloat(cfg, "tanh_fp8_e4m3_lanes4", "tanh", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("tanh_bf16_lanes4", "tanh", cfg => runActFloat(cfg, "tanh_bf16_lanes4", "tanh", "BF16", 8, 7, () => BF16(), 16, 4, Seq(-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0)))
  )

  private val softmaxSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("softmax_fp4_c4", "softmax", cfg => runSoftmax(cfg, "softmax_fp4_c4", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 3, 4, Seq(-1.0, 0.0, 1.0, 1.5))),
    OracleSpec("softmax_fp8_e4m3_c4", "softmax", cfg => runSoftmax(cfg, "softmax_fp8_e4m3_c4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, Seq(-2.0, -1.0, 0.0, 0.5, 1.0, 2.0))),
    OracleSpec("softmax_fp8_e5m2_c4", "softmax", cfg => runSoftmax(cfg, "softmax_fp8_e5m2_c4", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 3, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("softmax_bf16_c4", "softmax", cfg => runSoftmax(cfg, "softmax_bf16_c4", "BF16", 8, 7, () => BF16(), 3, 4, Seq(-3.0, -1.5, -0.25, 0.0, 0.5, 1.5, 3.0))),
    OracleSpec("softmax_fp8_e4m3_c3", "softmax", cfg => runSoftmax(cfg, "softmax_fp8_e4m3_c3", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 3, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("softmax_fp8_e4m3_c6", "softmax", cfg => runSoftmax(cfg, "softmax_fp8_e4m3_c6", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 6, Seq(-2.0, -1.0, 0.0, 1.0, 2.0))),
    OracleSpec("softmax_bf16_c3", "softmax", cfg => runSoftmax(cfg, "softmax_bf16_c3", "BF16", 8, 7, () => BF16(), 3, 3, Seq(-3.0, -1.5, 0.0, 1.5, 3.0))),
    OracleSpec("softmax_bf16_c6", "softmax", cfg => runSoftmax(cfg, "softmax_bf16_c6", "BF16", 8, 7, () => BF16(), 2, 6, Seq(-3.0, -1.5, 0.0, 1.5, 3.0)))
  )

  val specs: Seq[OracleSpec] =
    leakyReluSpecs ++ divSpecs ++ expSpecs ++ logSpecs ++ sqrtSpecs ++ rsqrtSpecs ++ recipSpecs ++ sigmoidSpecs ++ tanhSpecs ++ softmaxSpecs

  private def wireUnary[T <: Data](a: Tensor[T], c: Tensor[T], cd: ClockDomain, bits: Seq[Long], n: Int, lanes: Int, seedBase: Long): Seq[Long] = {
    cd.forkStimulus(10)
    a.stream.valid #= false
    c.stream.ready #= false
    cd.waitSampling(3)
    val drv = fork { driveTensor(a, cd, bits, lanes, new Random(seedBase ^ 0x11L)) }
    val out = collectTensor(c, cd, n, lanes, new Random(seedBase ^ 0x22L))
    drv.join()
    out
  }

  private def runLeakyCore[T <: Data](cfg: OracleConfig, caseId: String, dt: String, fn: () => HardType[T], n: Int, lanes: Int, xBits: Seq[Long]): Unit = {
    val shift = 2
    var yBits = Seq.empty[Long]
    simConfig(caseId).compile(LeakyReLUOp(fn(), Seq(n), lanes, shift)).doSim { d =>
      yBits = wireUnary(d.io.x, d.io.y, d.clockDomain, xBits, n, lanes, cfg.seed ^ caseId.hashCode.toLong)
    }
    writeCaseJson(cfg.outDir, caseId, "leaky_relu", dt, dt, cfg.seed,
      Map("lanes" -> lanes, "n" -> n, "shift" -> shift), Seq(("x", Seq(n), xBits)), Seq(("y", Seq(n), yBits)))
  }

  private def runLeakySInt(cfg: OracleConfig, cid: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, l: Int, lo: Int, hi: Int): Unit =
    runLeakyCore(cfg, cid, dt, fn, n, l, genSIntValues(n, bits, lo, hi, Seq(0, -1, 1, -4, 4, lo, hi).take(n), new Random(cfg.seed ^ cid.hashCode.toLong)))

  private def runLeakyUInt(cfg: OracleConfig, cid: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, l: Int, hi: Int): Unit =
    runLeakyCore(cfg, cid, dt, fn, n, l, genUIntValues(n, bits, 0, hi, Seq(0, 1, hi).take(n), new Random(cfg.seed ^ cid.hashCode.toLong)))

  private def runLeakyFloat(cfg: OracleConfig, cid: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, l: Int, fixed: Seq[Double], pool: Seq[Double]): Unit =
    runLeakyCore(cfg, cid, dt, fn, n, l, genFloatFromPool(n, e, m, fixed, pool, new Random(cfg.seed ^ cid.hashCode.toLong)))

  private def runDivCore[T <: Data](cfg: OracleConfig, cid: String, dt: String, fn: () => HardType[T], n: Int, l: Int, aBits: Seq[Long], bBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(cid).compile(DivOp(fn(), Seq(n), l)).doSim { d =>
      d.clockDomain.forkStimulus(10)
      d.io.a.stream.valid #= false
      d.io.b.stream.valid #= false
      d.io.c.stream.ready #= false
      d.clockDomain.waitSampling(3)
      val drvA = fork { driveTensor(d.io.a, d.clockDomain, aBits, l, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(d.io.b, d.clockDomain, bBits, l, new Random(seedBase ^ 0x22L)) }
      cBits = collectTensor(d.io.c, d.clockDomain, n, l, new Random(seedBase ^ 0x33L))
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, cid, "div", dt, dt, cfg.seed, Map("lanes" -> l, "n" -> n),
      Seq(("a", Seq(n), aBits), ("b", Seq(n), bBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runDivSInt(cfg: OracleConfig, cid: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, l: Int, lo: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    runDivCore(cfg, cid, dt, fn, n, l,
      genSIntValues(n, bits, lo, hi, Seq(0, -7, 7, lo, hi).take(n), rng),
      genNonZeroSInt(n, bits, lo, hi, Seq(1, -1, 2, -2, 3).take(n), rng))
  }

  private def runDivUInt(cfg: OracleConfig, cid: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, l: Int, hi: Int): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    runDivCore(cfg, cid, dt, fn, n, l,
      genUIntValues(n, bits, 0, hi, Seq(0, 1, hi).take(n), rng),
      genNonZeroUInt(n, bits, 1, hi, Seq(1, 2, 3).take(n), rng))
  }

  private def runDivFloat(cfg: OracleConfig, cid: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, l: Int, aPool: Seq[Double], bPool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    runDivCore(cfg, cid, dt, fn, n, l,
      genFloatFromPool(n, e, m, aPool.take(4), aPool, rng),
      genFloatFromPool(n, e, m, bPool.take(4), bPool, rng))
  }

  private def runUnaryCore[T <: Data](cfg: OracleConfig, cid: String, op: String, dt: String, fn: () => HardType[T], n: Int, l: Int, aBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    op match {
      case "exp"        => simConfig(cid).compile(ExpOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
      case "log"        => simConfig(cid).compile(LogOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
      case "sqrt"       => simConfig(cid).compile(SqrtOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
      case "rsqrt"      => simConfig(cid).compile(RsqrtOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
      case "reciprocal" => simConfig(cid).compile(ReciprocalOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
    }
    writeCaseJson(cfg.outDir, cid, op, dt, dt, cfg.seed, Map("lanes" -> l, "n" -> n), Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runUnaryFloat(cfg: OracleConfig, cid: String, op: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, l: Int, fixed: Seq[Double], pool: Seq[Double]): Unit =
    runUnaryCore(cfg, cid, op, dt, fn, n, l, genFloatFromPool(n, e, m, fixed, pool, new Random(cfg.seed ^ cid.hashCode.toLong)))

  private def runUnarySInt(cfg: OracleConfig, cid: String, op: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, l: Int): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = op match {
      case "exp"        => genSIntValues(n, bits, -4, 4, Seq(-4, -1, 0, 1, 2, 4), rng)
      case "sqrt"       => genSIntValues(n, bits, 0, 32000, Seq(0, 1, 4, 9, 100, 1024, 16384), rng)
      case "reciprocal" => genNonZeroSInt(n, bits, -10, 10, Seq(-4, -2, -1, 1, 2, 4), rng)
      case _            => genSIntValues(n, bits, 1, 100, Seq(1, 2, 4, 9, 16, 64), rng)
    }
    runUnaryCore(cfg, cid, op, dt, fn, n, l, aBits)
  }

  private def runUnaryUInt(cfg: OracleConfig, cid: String, op: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, l: Int): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = op match {
      case "exp"        => genUIntValues(n, bits, 0, 5, Seq(0, 1, 2, 3, 4, 5), rng)
      case "reciprocal" => genNonZeroUInt(n, bits, 1, 16, Seq(1, 2, 3, 4, 8), rng)
      case _            => genUIntValues(n, bits, 1, 255, Seq(1, 4, 9, 16, 64, 144, 255), rng)
    }
    runUnaryCore(cfg, cid, op, dt, fn, n, l, aBits)
  }

  private def runActFloat(cfg: OracleConfig, cid: String, op: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, l: Int, pool: Seq[Double]): Unit = {
    val aBits = genFloatFromPool(n, e, m, pool.take(4), pool, new Random(cfg.seed ^ cid.hashCode.toLong))
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    op match {
      case "sigmoid" => simConfig(cid).compile(SigmoidOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
      case "tanh"    => simConfig(cid).compile(TanhOp(fn(), Seq(n), l)).doSim(d => cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase))
    }
    writeCaseJson(cfg.outDir, cid, op, dt, dt, cfg.seed, Map("lanes" -> l, "n" -> n), Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runActQuantInt[T <: Data](cfg: OracleConfig, cid: String, op: String, dt: String, bits: Int, signed: Boolean, fn: () => HardType[T], n: Int, l: Int): Unit = {
    val inScale = 0.05
    val inZp = if (signed) 0 else 128
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val aBits = if (signed) genSIntValues(n, bits, -100, 100, Seq(-80, -20, 0, 20, 80), rng)
                else genUIntValues(n, bits, 28, 228, Seq(48, 108, 128, 148, 208), rng)
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var cBits = Seq.empty[Long]
    op match {
      case "sigmoid" => simConfig(cid).compile(SigmoidOp(fn(), Seq(n), l, inputScale = inScale, inputZeroPoint = inZp)).doSim { d =>
        cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase)
      }
      case "tanh" => simConfig(cid).compile(TanhOp(fn(), Seq(n), l, inputScale = inScale, inputZeroPoint = inZp)).doSim { d =>
        cBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, n, l, seedBase)
      }
    }
    writeCaseJson(cfg.outDir, cid, op, dt, dt, cfg.seed,
      Map("lanes" -> l, "n" -> n, "input_scale" -> inScale, "input_zp" -> inZp),
      Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runSoftmax(cfg: OracleConfig, cid: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], seqLen: Int, channels: Int, pool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ cid.hashCode.toLong)
    val xBits = genFloatFromPool(seqLen * channels, e, m, pool.take(channels min pool.length), pool, rng)
    val seedBase = cfg.seed ^ cid.hashCode.toLong
    var yBits = Seq.empty[Long]
    simConfig(cid).compile(Softmax1D(fn(), channels, seqLen)).doSim { d =>
      yBits = wireUnary(d.io.x, d.io.y, d.clockDomain, xBits, seqLen * channels, channels, seedBase)
    }
    writeCaseJson(cfg.outDir, cid, "softmax", dt, dt, cfg.seed,
      Map("seq_len" -> seqLen, "channels" -> channels, "lanes" -> channels),
      Seq(("x", Seq(seqLen, channels), xBits)), Seq(("y", Seq(seqLen, channels), yBits)))
  }
}
