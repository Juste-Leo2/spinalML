// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.activations.ReLUOp
import spinalML.dtypes._
import spinalML.ops.{AbsOp, AddOp, MulOp, ScaleAddOp, SubOp}
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** Elementwise RTL oracle trace generators (ReLU, Add, Sub, Mul, Abs, ScaleAdd). */
object ElementwiseOracle {

  private case class FloatCfg(name: String, expBits: Int, mantBits: Int, fn: () => HardType[FloatML])
  private case class IntCfg(name: String, bits: Int, signed: Boolean, sFn: () => HardType[SInt], uFn: () => HardType[UInt])

  private val floatTypes = Seq(
    FloatCfg("FP4_E2M1", 2, 1, () => FP4_E2M1()),
    FloatCfg("FP8_E4M3", 4, 3, () => FP8_E4M3()),
    FloatCfg("FP8_E5M2", 5, 2, () => FP8_E5M2()),
    FloatCfg("BF16", 8, 7, () => BF16())
  )

  private val reluSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("relu_i4_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i4_lanes2", "I4", 4, () => I4(), 16, 2, -8, 7, Seq(0, -1, 1, -8, 7, -3, 5, -7))),
    OracleSpec("relu_i8_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes2", "I8", 8, () => I8(), 16, 2, -128, 127, Seq(0, -1, 1, -128, 127, -42, 42, -17))),
    OracleSpec("relu_i16_lanes2", "relu", cfg => runReluSInt(cfg, "relu_i16_lanes2", "I16", 16, () => I16(), 16, 2, -32768, 32767, Seq(0, -1, 1, -32768, 32767, -1024, 2048, -17))),
    OracleSpec("relu_u4_lanes2", "relu", cfg => runReluUInt(cfg, "relu_u4_lanes2", "U4", 4, () => U4(), 16, 2, 0, 15, Seq(0, 1, 7, 8, 15))),
    OracleSpec("relu_u8_lanes2", "relu", cfg => runReluUInt(cfg, "relu_u8_lanes2", "U8", 8, () => U8(), 16, 2, 0, 255, Seq(0, 1, 127, 128, 255))),
    OracleSpec("relu_fp4_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 2.0, -3.0), 3.0)),
    OracleSpec("relu_fp8_e4m3_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -240.0, 448.0), 16.0)),
    OracleSpec("relu_fp8_e5m2_lanes2", "relu", cfg => runReluFloat(cfg, "relu_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.5, -0.5, -128.0, 128.0), 16.0)),
    OracleSpec("relu_bf16_lanes2", "relu", cfg => runReluFloat(cfg, "relu_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -127.5, 127.5), 8.0)),
    OracleSpec("relu_i8_lanes1", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes1", "I8", 8, () => I8(), 8, 1, -128, 127, Seq(0, -1, 1, -128, 127))),
    OracleSpec("relu_i8_lanes4", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes4", "I8", 8, () => I8(), 16, 4, -128, 127, Seq(0, -1, 1, -128, 127, -50))),
    OracleSpec("relu_i8_lanes3_n10", "relu", cfg => runReluSInt(cfg, "relu_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -128, 127, Seq(0, -1, 1, -128, 127, -19))),
    OracleSpec("relu_fp8_e4m3_lanes1", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, -0.0, 1.0, -2.5), 12.0)),
    OracleSpec("relu_fp8_e4m3_lanes4", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, -0.0, 1.0, -2.5, 4.0, -8.0), 12.0)),
    OracleSpec("relu_fp8_e4m3_lanes3_n10", "relu", cfg => runReluFloat(cfg, "relu_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, -0.0, 1.0, -2.5, -16.0), 12.0))
  )

  private val addSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("add_i4_lanes2", "add", cfg => runBinSInt(cfg, "add_i4_lanes2", "add", 4, () => I4(), 16, 2, -4, 3, Seq(0, -1, 1, -4, 3), Seq(0, 1, -1, -4, 3))),
    OracleSpec("add_i8_lanes2", "add", cfg => runBinSInt(cfg, "add_i8_lanes2", "add", 8, () => I8(), 16, 2, -60, 60, Seq(0, -1, 1, -60, 60, 15, -32, 40), Seq(0, 1, -1, -60, 60, -15, 32, -40))),
    OracleSpec("add_i16_lanes2", "add", cfg => runBinSInt(cfg, "add_i16_lanes2", "add", 16, () => I16(), 16, 2, -16000, 16000, Seq(0, -1, 1, -16000, 16000, 1234, -5678), Seq(0, 1, -1, -16000, 16000, -1234, 5678))),
    OracleSpec("add_u4_lanes2", "add", cfg => runBinUInt(cfg, "add_u4_lanes2", "add", 4, () => U4(), 16, 2, 0, 7, Seq(0, 1, 3, 7), Seq(0, 2, 4, 7))),
    OracleSpec("add_u8_lanes2", "add", cfg => runBinUInt(cfg, "add_u8_lanes2", "add", 8, () => U8(), 16, 2, 0, 120, Seq(0, 1, 64, 120), Seq(0, 15, 64, 120))),
    OracleSpec("add_fp4_lanes2", "add", cfg => runBinFloat(cfg, "add_fp4_lanes2", "add", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 1.5, -1.5), Seq(0.0, 1.0, -1.0, 1.0, 1.5, -1.5), Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("add_fp8_e4m3_lanes2", "add", cfg => runBinFloat(cfg, "add_fp8_e4m3_lanes2", "add", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 10.0, -16.0), Seq(0.0, 1.0, 2.5, -1.5, -10.0, 3.0), Seq(-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("add_fp8_e5m2_lanes2", "add", cfg => runBinFloat(cfg, "add_fp8_e5m2_lanes2", "add", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 8.0, -16.0), Seq(0.0, 1.0, 2.5, -1.5, -8.0, 4.0), Seq(-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("add_bf16_lanes2", "add", cfg => runBinFloat(cfg, "add_bf16_lanes2", "add", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, 1.0, -1.0, 10.5, -20.25, 100.0, -0.125), Seq(0.0, 1.0, -1.0, 0.5, 20.25, 20.25, -100.0, 0.375), Seq(-8.0, -3.5, -1.25, 0.0, 0.5, 2.25, 6.5))),
    OracleSpec("add_i8_lanes1", "add", cfg => runBinSInt(cfg, "add_i8_lanes1", "add", 8, () => I8(), 8, 1, -60, 60, Seq(0, -60, 60), Seq(0, 60, -30))),
    OracleSpec("add_i8_lanes4", "add", cfg => runBinSInt(cfg, "add_i8_lanes4", "add", 8, () => I8(), 16, 4, -60, 60, Seq(0, -60, 60, 12), Seq(0, 60, -30, -12))),
    OracleSpec("add_i8_lanes3_n10", "add", cfg => runBinSInt(cfg, "add_i8_lanes3_n10", "add", 8, () => I8(), 10, 3, -60, 60, Seq(0, -60, 60, 7), Seq(0, 60, -30, 8))),
    OracleSpec("add_fp8_e4m3_lanes1", "add", cfg => runBinFloat(cfg, "add_fp8_e4m3_lanes1", "add", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("add_fp8_e4m3_lanes4", "add", cfg => runBinFloat(cfg, "add_fp8_e4m3_lanes4", "add", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, 1.5, -2.5, 4.0), Seq(0.0, 2.5, 1.5, -2.0), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("add_fp8_e4m3_lanes3_n10", "add", cfg => runBinFloat(cfg, "add_fp8_e4m3_lanes3_n10", "add", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0)))
  )

  private val subSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("sub_i4_lanes2", "sub", cfg => runBinSInt(cfg, "sub_i4_lanes2", "sub", 4, () => I4(), 16, 2, -4, 3, Seq(0, -4, 3, -1), Seq(0, -4, 3, 2))),
    OracleSpec("sub_i8_lanes2", "sub", cfg => runBinSInt(cfg, "sub_i8_lanes2", "sub", 8, () => I8(), 16, 2, -60, 60, Seq(0, -60, 60, 15), Seq(0, -60, 60, -15))),
    OracleSpec("sub_i16_lanes2", "sub", cfg => runBinSInt(cfg, "sub_i16_lanes2", "sub", 16, () => I16(), 16, 2, -16000, 16000, Seq(0, -16000, 16000), Seq(0, -16000, 16000))),
    OracleSpec("sub_u4_lanes2", "sub", cfg => runSubUIntOrdered(cfg, "sub_u4_lanes2", "U4", 4, () => U4(), 16, 2, 15)),
    OracleSpec("sub_u8_lanes2", "sub", cfg => runSubUIntOrdered(cfg, "sub_u8_lanes2", "U8", 8, () => U8(), 16, 2, 255)),
    OracleSpec("sub_fp4_lanes2", "sub", cfg => runBinFloat(cfg, "sub_fp4_lanes2", "sub", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, 1.5, -1.5, 1.0), Seq(0.0, 1.5, -1.5, -1.0), Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("sub_fp8_e4m3_lanes2", "sub", cfg => runBinFloat(cfg, "sub_fp8_e4m3_lanes2", "sub", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, 1.5, -2.5, 8.0), Seq(0.0, 1.5, 2.5, -4.0), Seq(-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("sub_fp8_e5m2_lanes2", "sub", cfg => runBinFloat(cfg, "sub_fp8_e5m2_lanes2", "sub", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, 1.5, -2.5, 8.0), Seq(0.0, 1.5, 2.5, -4.0), Seq(-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0))),
    OracleSpec("sub_bf16_lanes2", "sub", cfg => runBinFloat(cfg, "sub_bf16_lanes2", "sub", 8, 7, () => BF16(), 16, 2, Seq(0.0, 10.5, -20.25, 100.0), Seq(0.0, 20.25, -20.25, 100.0), Seq(-8.0, -3.5, 0.0, 1.5, 6.5))),
    OracleSpec("sub_i8_lanes1", "sub", cfg => runBinSInt(cfg, "sub_i8_lanes1", "sub", 8, () => I8(), 8, 1, -60, 60, Seq(0, -60, 60), Seq(0, 30, -30))),
    OracleSpec("sub_i8_lanes4", "sub", cfg => runBinSInt(cfg, "sub_i8_lanes4", "sub", 8, () => I8(), 16, 4, -60, 60, Seq(0, -60, 60), Seq(0, 30, -30))),
    OracleSpec("sub_i8_lanes3_n10", "sub", cfg => runBinSInt(cfg, "sub_i8_lanes3_n10", "sub", 8, () => I8(), 10, 3, -60, 60, Seq(0, -60, 60), Seq(0, 30, -30))),
    OracleSpec("sub_fp8_e4m3_lanes1", "sub", cfg => runBinFloat(cfg, "sub_fp8_e4m3_lanes1", "sub", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("sub_fp8_e4m3_lanes4", "sub", cfg => runBinFloat(cfg, "sub_fp8_e4m3_lanes4", "sub", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0))),
    OracleSpec("sub_fp8_e4m3_lanes3_n10", "sub", cfg => runBinFloat(cfg, "sub_fp8_e4m3_lanes3_n10", "sub", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.5, 1.5), Seq(-4.0, -1.0, 0.0, 1.0, 4.0)))
  )

  private val mulSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("mul_i4_lanes2", "mul", cfg => runBinSInt(cfg, "mul_i4_lanes2", "mul", 4, () => I4(), 16, 2, -2, 2, Seq(0, -2, 2, 1, -1), Seq(0, 3, -3, 2, -2))),
    OracleSpec("mul_i8_lanes2", "mul", cfg => runBinSInt(cfg, "mul_i8_lanes2", "mul", 8, () => I8(), 16, 2, -11, 11, Seq(0, -1, 1, -11, 11, -10), Seq(0, 1, -1, 11, -11, 12))),
    OracleSpec("mul_i16_lanes2", "mul", cfg => runBinSInt(cfg, "mul_i16_lanes2", "mul", 16, () => I16(), 16, 2, -180, 180, Seq(0, -1, 1, -180, 180), Seq(0, 1, -1, 180, -180))),
    OracleSpec("mul_u4_lanes2", "mul", cfg => runBinUInt(cfg, "mul_u4_lanes2", "mul", 4, () => U4(), 16, 2, 0, 3, Seq(0, 1, 3, 5), Seq(0, 2, 5, 3))),
    OracleSpec("mul_u8_lanes2", "mul", cfg => runBinUInt(cfg, "mul_u8_lanes2", "mul", 8, () => U8(), 16, 2, 0, 15, Seq(0, 1, 15, 16), Seq(0, 2, 15, 15))),
    OracleSpec("mul_fp4_lanes2", "mul", cfg => runBinFloat(cfg, "mul_fp4_lanes2", "mul", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, 1.0, -1.5, 2.0), Seq(0.0, 1.5, 1.5, -1.0, 1.5), Seq(-1.5, -1.0, 0.0, 1.0, 1.5))),
    OracleSpec("mul_fp8_e4m3_lanes2", "mul", cfg => runBinFloat(cfg, "mul_fp8_e4m3_lanes2", "mul", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 16.0), Seq(0.0, 2.5, 2.5, -4.0, 0.5), Seq(-4.0, -2.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0, 4.0))),
    OracleSpec("mul_fp8_e5m2_lanes2", "mul", cfg => runBinFloat(cfg, "mul_fp8_e5m2_lanes2", "mul", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, 1.5, -2.5, 16.0), Seq(0.0, 2.5, 2.5, -4.0, 0.5), Seq(-4.0, -2.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0, 4.0))),
    OracleSpec("mul_bf16_lanes2", "mul", cfg => runBinFloat(cfg, "mul_bf16_lanes2", "mul", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, 1.5, -2.25, 20.25), Seq(0.0, 2.25, -4.0, 10.5, -0.5), Seq(-8.0, -2.5, -0.5, 0.0, 0.5, 2.5, 8.0))),
    OracleSpec("mul_i8_lanes1", "mul", cfg => runBinSInt(cfg, "mul_i8_lanes1", "mul", 8, () => I8(), 8, 1, -11, 11, Seq(0, -11, 11), Seq(0, 11, -11))),
    OracleSpec("mul_i8_lanes4", "mul", cfg => runBinSInt(cfg, "mul_i8_lanes4", "mul", 8, () => I8(), 16, 4, -11, 11, Seq(0, -11, 11), Seq(0, 11, -11))),
    OracleSpec("mul_i8_lanes3_n10", "mul", cfg => runBinSInt(cfg, "mul_i8_lanes3_n10", "mul", 8, () => I8(), 10, 3, -11, 11, Seq(0, -11, 11), Seq(0, 11, -11))),
    OracleSpec("mul_fp8_e4m3_lanes1", "mul", cfg => runBinFloat(cfg, "mul_fp8_e4m3_lanes1", "mul", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.0, 1.5), Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("mul_fp8_e4m3_lanes4", "mul", cfg => runBinFloat(cfg, "mul_fp8_e4m3_lanes4", "mul", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.0, 1.5), Seq(-4.0, -1.5, 0.0, 1.5, 4.0))),
    OracleSpec("mul_fp8_e4m3_lanes3_n10", "mul", cfg => runBinFloat(cfg, "mul_fp8_e4m3_lanes3_n10", "mul", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, 1.5, -2.5), Seq(0.0, 2.0, 1.5), Seq(-4.0, -1.5, 0.0, 1.5, 4.0)))
  )

  private val absSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("abs_i4_lanes2", "abs", cfg => runAbsSInt(cfg, "abs_i4_lanes2", "I4", 4, () => I4(), 16, 2, -7, 7, Seq(0, -1, 1, -7, 7))),
    OracleSpec("abs_i8_lanes2", "abs", cfg => runAbsSInt(cfg, "abs_i8_lanes2", "I8", 8, () => I8(), 16, 2, -127, 127, Seq(0, -1, 1, -127, 127, -42, 42))),
    OracleSpec("abs_i16_lanes2", "abs", cfg => runAbsSInt(cfg, "abs_i16_lanes2", "I16", 16, () => I16(), 16, 2, -32767, 32767, Seq(0, -1, 1, -32767, 32767))),
    OracleSpec("abs_u4_lanes2", "abs", cfg => runAbsUInt(cfg, "abs_u4_lanes2", "U4", 4, () => U4(), 16, 2, 0, 15, Seq(0, 1, 7, 15))),
    OracleSpec("abs_u8_lanes2", "abs", cfg => runAbsUInt(cfg, "abs_u8_lanes2", "U8", 8, () => U8(), 16, 2, 0, 255, Seq(0, 1, 128, 255))),
    OracleSpec("abs_fp4_lanes2", "abs", cfg => runAbsFloat(cfg, "abs_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(0.0, -0.0, -1.0, 1.5, -3.0), 3.0)),
    OracleSpec("abs_fp8_e4m3_lanes2", "abs", cfg => runAbsFloat(cfg, "abs_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(0.0, -0.0, -1.5, 2.5, -448.0), 16.0)),
    OracleSpec("abs_fp8_e5m2_lanes2", "abs", cfg => runAbsFloat(cfg, "abs_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(0.0, -0.0, -1.5, 2.5, -128.0), 16.0)),
    OracleSpec("abs_bf16_lanes2", "abs", cfg => runAbsFloat(cfg, "abs_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(0.0, -0.0, -1.0, 0.25, -127.5), 16.0)),
    OracleSpec("abs_i8_lanes1", "abs", cfg => runAbsSInt(cfg, "abs_i8_lanes1", "I8", 8, () => I8(), 8, 1, -127, 127, Seq(0, -127, 127))),
    OracleSpec("abs_i8_lanes4", "abs", cfg => runAbsSInt(cfg, "abs_i8_lanes4", "I8", 8, () => I8(), 16, 4, -127, 127, Seq(0, -127, 127))),
    OracleSpec("abs_i8_lanes3_n10", "abs", cfg => runAbsSInt(cfg, "abs_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, -127, 127, Seq(0, -127, 127))),
    OracleSpec("abs_fp8_e4m3_lanes1", "abs", cfg => runAbsFloat(cfg, "abs_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(0.0, -0.0, -2.5), 12.0)),
    OracleSpec("abs_fp8_e4m3_lanes4", "abs", cfg => runAbsFloat(cfg, "abs_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(0.0, -0.0, -2.5, 4.0), 12.0)),
    OracleSpec("abs_fp8_e4m3_lanes3_n10", "abs", cfg => runAbsFloat(cfg, "abs_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(0.0, -0.0, -2.5, -16.0), 12.0))
  )

  private val scaleAddSpecs: Seq[OracleSpec] = Seq(
    OracleSpec("scale_add_i4_lanes2", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i4_lanes2", "I4", 4, () => I4(), 16, 2, 2, -2, 2)),
    OracleSpec("scale_add_i8_lanes2", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i8_lanes2", "I8", 8, () => I8(), 16, 2, 9, -20, 20)),
    OracleSpec("scale_add_i16_lanes2", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i16_lanes2", "I16", 16, () => I16(), 16, 2, 150, -500, 500)),
    OracleSpec("scale_add_u4_lanes2", "scale_add", cfg => runScaleAddUInt(cfg, "scale_add_u4_lanes2", "U4", 4, () => U4(), 16, 2, 3, 5)),
    OracleSpec("scale_add_u8_lanes2", "scale_add", cfg => runScaleAddUInt(cfg, "scale_add_u8_lanes2", "U8", 8, () => U8(), 16, 2, 12, 50)),
    OracleSpec("scale_add_fp4_lanes2", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp4_lanes2", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 16, 2, Seq(-1.0, 0.0, 1.0, 1.5), Seq(-1.0, 0.0, 1.0))),
    OracleSpec("scale_add_fp8_e4m3_lanes2", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp8_e4m3_lanes2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 2, Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0), Seq(-1.5, -0.5, 0.0, 0.5, 1.5))),
    OracleSpec("scale_add_fp8_e5m2_lanes2", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp8_e5m2_lanes2", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 16, 2, Seq(-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0), Seq(-1.5, 0.0, 1.5))),
    OracleSpec("scale_add_bf16_lanes2", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_bf16_lanes2", "BF16", 8, 7, () => BF16(), 16, 2, Seq(-4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0), Seq(-2.25, -0.5, 0.0, 0.5, 2.25))),
    OracleSpec("scale_add_i8_lanes1", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i8_lanes1", "I8", 8, () => I8(), 8, 1, 9, -20, 20)),
    OracleSpec("scale_add_i8_lanes4", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i8_lanes4", "I8", 8, () => I8(), 16, 4, 9, -20, 20)),
    OracleSpec("scale_add_i8_lanes3_n10", "scale_add", cfg => runScaleAddSInt(cfg, "scale_add_i8_lanes3_n10", "I8", 8, () => I8(), 10, 3, 9, -20, 20)),
    OracleSpec("scale_add_fp8_e4m3_lanes1", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp8_e4m3_lanes1", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 8, 1, Seq(-2.0, -1.0, 0.0, 1.0, 2.0), Seq(-1.0, 0.0, 1.0))),
    OracleSpec("scale_add_fp8_e4m3_lanes4", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp8_e4m3_lanes4", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 16, 4, Seq(-2.0, -1.0, 0.0, 1.0, 2.0), Seq(-1.0, 0.0, 1.0))),
    OracleSpec("scale_add_fp8_e4m3_lanes3_n10", "scale_add", cfg => runScaleAddFloat(cfg, "scale_add_fp8_e4m3_lanes3_n10", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 10, 3, Seq(-2.0, -1.0, 0.0, 1.0, 2.0), Seq(-1.0, 0.0, 1.0)))
  )

  val specs: Seq[OracleSpec] = reluSpecs ++ addSpecs ++ subSpecs ++ mulSpecs ++ absSpecs ++ scaleAddSpecs

  private def runRelu[T <: Data](cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T], n: Int, lanes: Int, xBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var yBits = Seq.empty[Long]
    simConfig(caseId).compile(ReLUOp(dtypeFn(), Seq(n), lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, lanes, new Random(seedBase ^ 0x11L)) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, n, lanes, new Random(seedBase ^ 0x22L))
      drv.join()
    }
    writeCaseJson(cfg.outDir, caseId, "relu", dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("x", Seq(n), xBits)), Seq(("y", Seq(n), yBits)))
  }

  private def runReluSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]): Unit =
    runRelu(cfg, caseId, dt, fn, n, lanes, genSIntValues(n, bits, lo, hi, fixed, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runReluUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]): Unit =
    runRelu(cfg, caseId, dt, fn, n, lanes, genUIntValues(n, bits, lo, hi, fixed, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runReluFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, lanes: Int, fixed: Seq[Double], scale: Double): Unit =
    runRelu(cfg, caseId, dt, fn, n, lanes, genFloatValues(n, e, m, fixed, scale, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def dtypeNameFromSInt(bits: Int): String = s"I$bits"
  private def dtypeNameFromUInt(bits: Int): String = s"U$bits"
  private def dtypeNameFromFloat(e: Int, m: Int): String = (e, m) match {
    case (2, 1) => "FP4_E2M1"
    case (4, 3) => "FP8_E4M3"
    case (5, 2) => "FP8_E5M2"
    case (8, 7) => "BF16"
    case _      => s"F${e}M${m}"
  }

  private def runBin[T <: Data](cfg: OracleConfig, caseId: String, op: String, dtypeName: String, dtypeFn: () => HardType[T], n: Int, lanes: Int, aBits: Seq[Long], bBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]
    def wireStreams(a: SpinalMLTensor[T], b: SpinalMLTensor[T], c: SpinalMLTensor[T], cd: ClockDomain): Unit = {
      cd.forkStimulus(10)
      a.stream.valid #= false
      b.stream.valid #= false
      c.stream.ready #= false
      cd.waitSampling(3)
      val drvA = fork { driveTensor(a, cd, aBits, lanes, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(b, cd, bBits, lanes, new Random(seedBase ^ 0x22L)) }
      cBits = collectTensor(c, cd, n, lanes, new Random(seedBase ^ 0x33L))
      drvA.join()
      drvB.join()
    }
    op match {
      case "add" => simConfig(caseId).compile(AddOp(dtypeFn(), Seq(n), lanes)).doSim(d => wireStreams(d.io.a, d.io.b, d.io.c, d.clockDomain))
      case "sub" => simConfig(caseId).compile(SubOp(dtypeFn(), Seq(n), lanes)).doSim(d => wireStreams(d.io.a, d.io.b, d.io.c, d.clockDomain))
      case "mul" => simConfig(caseId).compile(MulOp(dtypeFn(), Seq(n), lanes)).doSim(d => wireStreams(d.io.a, d.io.b, d.io.c, d.clockDomain))
    }
    writeCaseJson(cfg.outDir, caseId, op, dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("a", Seq(n), aBits), ("b", Seq(n), bBits)), Seq(("c", Seq(n), cBits)))
  }

  private type SpinalMLTensor[T <: Data] = spinalML.tensors.Tensor[T]

  private def runBinSInt(cfg: OracleConfig, caseId: String, op: String, bits: Int, fn: () => HardType[SInt], n: Int, lanes: Int, lo: Int, hi: Int, fixedA: Seq[Int], fixedB: Seq[Int]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBin(cfg, caseId, op, dtypeNameFromSInt(bits), fn, n, lanes,
      genSIntValues(n, bits, lo, hi, fixedA, rng), genSIntValues(n, bits, lo, hi, fixedB, rng))
  }

  private def runBinUInt(cfg: OracleConfig, caseId: String, op: String, bits: Int, fn: () => HardType[UInt], n: Int, lanes: Int, lo: Int, hi: Int, fixedA: Seq[Int], fixedB: Seq[Int]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBin(cfg, caseId, op, dtypeNameFromUInt(bits), fn, n, lanes,
      genUIntValues(n, bits, lo, hi, fixedA, rng), genUIntValues(n, bits, lo, hi, fixedB, rng))
  }

  private def runSubUIntOrdered(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, lanes: Int, maxVal: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val pairs = Seq((0, 0), (maxVal, 0), (maxVal, maxVal), (7, 3)) ++ Seq.fill(n - 4) {
      val a = rng.nextInt(maxVal + 1)
      val b = if (a == 0) 0 else rng.nextInt(a + 1)
      (a, b)
    }
    runBin(cfg, caseId, "sub", dt, fn, n, lanes,
      pairs.map(p => encodeUIntBits(p._1, bits)), pairs.map(p => encodeUIntBits(p._2, bits)))
  }

  private def runBinFloat(cfg: OracleConfig, caseId: String, op: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, lanes: Int, fixedA: Seq[Double], fixedB: Seq[Double], pool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runBin(cfg, caseId, op, dtypeNameFromFloat(e, m), fn, n, lanes,
      genFloatFromPool(n, e, m, fixedA, pool, rng), genFloatFromPool(n, e, m, fixedB, pool, rng))
  }

  private def runAbs[T <: Data](cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T], n: Int, lanes: Int, aBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(caseId).compile(AbsOp(dtypeFn(), Seq(n), lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.a.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(seedBase ^ 0x11L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, n, lanes, new Random(seedBase ^ 0x22L))
      drv.join()
    }
    writeCaseJson(cfg.outDir, caseId, "abs", dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("a", Seq(n), aBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runAbsSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]): Unit =
    runAbs(cfg, caseId, dt, fn, n, lanes, genSIntValues(n, bits, lo, hi, fixed, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runAbsUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, lanes: Int, lo: Int, hi: Int, fixed: Seq[Int]): Unit =
    runAbs(cfg, caseId, dt, fn, n, lanes, genUIntValues(n, bits, lo, hi, fixed, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runAbsFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, lanes: Int, fixed: Seq[Double], scale: Double): Unit =
    runAbs(cfg, caseId, dt, fn, n, lanes, genFloatValues(n, e, m, fixed, scale, new Random(cfg.seed ^ caseId.hashCode.toLong)))

  private def runScaleAdd[T <: Data](cfg: OracleConfig, caseId: String, dtypeName: String, dtypeFn: () => HardType[T], n: Int, lanes: Int, xBits: Seq[Long], aBits: Seq[Long], bBits: Seq[Long]): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    var cBits = Seq.empty[Long]
    simConfig(caseId).compile(ScaleAddOp(dtypeFn(), Seq(n), lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.x.stream.valid #= false
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvX = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, lanes, new Random(seedBase ^ 0x11L)) }
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(seedBase ^ 0x22L)) }
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, lanes, new Random(seedBase ^ 0x33L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, n, lanes, new Random(seedBase ^ 0x44L))
      drvX.join()
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, caseId, "scale_add", dtypeName, dtypeName, cfg.seed,
      Map("lanes" -> lanes, "n" -> n), Seq(("x", Seq(n), xBits), ("a", Seq(n), aBits), ("b", Seq(n), bBits)), Seq(("c", Seq(n), cBits)))
  }

  private def runScaleAddSInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[SInt], n: Int, lanes: Int, mulMax: Int, loB: Int, hiB: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    val loM = -mulMax
    runScaleAdd(cfg, caseId, dt, fn, n, lanes,
      genSIntValues(n, bits, loM, mulMax, Seq(0, 1, -1, loM, mulMax), rng),
      genSIntValues(n, bits, loM, mulMax, Seq(0, -1, 1, mulMax, loM), rng),
      genSIntValues(n, bits, loB, hiB, Seq(0, 1, -1, loB, hiB), rng))
  }

  private def runScaleAddUInt(cfg: OracleConfig, caseId: String, dt: String, bits: Int, fn: () => HardType[UInt], n: Int, lanes: Int, mulMax: Int, bMax: Int): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runScaleAdd(cfg, caseId, dt, fn, n, lanes,
      genUIntValues(n, bits, 0, mulMax, Seq(0, 1, mulMax), rng),
      genUIntValues(n, bits, 0, mulMax, Seq(0, 1, mulMax), rng),
      genUIntValues(n, bits, 0, bMax, Seq(0, 1, bMax), rng))
  }

  private def runScaleAddFloat(cfg: OracleConfig, caseId: String, dt: String, e: Int, m: Int, fn: () => HardType[FloatML], n: Int, lanes: Int, pool: Seq[Double], bPool: Seq[Double]): Unit = {
    val rng = new Random(cfg.seed ^ caseId.hashCode.toLong)
    runScaleAdd(cfg, caseId, dt, fn, n, lanes,
      genFloatFromPool(n, e, m, Seq(0.0, 1.0, -1.0), pool, rng),
      genFloatFromPool(n, e, m, Seq(1.0, -1.0, 0.5), pool, rng),
      genFloatFromPool(n, e, m, Seq(0.0, 0.5, -0.5), bPool, rng))
  }
}
