// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.dtypes._
import spinalML.oracle.OracleHarness._
import spinalML.poolings._
import spinalML.tensors.Tensor

import scala.util.Random

/** MaxPool1D, AvgPool1D, MaxPool2D, and AvgPool2D RTL oracle trace generators (full 9 dtypes + variations). */
object PoolingOracle {

  private def wirePool[T <: Data](a: Tensor[T], c: Tensor[T], cd: ClockDomain, inBits: Seq[Long], inLanes: Int, outElems: Int, outLanes: Int, seedBase: Long): Seq[Long] = {
    cd.forkStimulus(10)
    a.stream.valid #= false
    c.stream.ready #= false
    cd.waitSampling(3)
    val drv = fork { driveTensor(a, cd, inBits, inLanes, new Random(seedBase ^ 0x11L)) }
    val out = collectTensor(c, cd, outElems, outLanes, new Random(seedBase ^ 0x22L))
    drv.join()
    out
  }

  private def genSInt(n: Int, bits: Int, seedBase: Long): Seq[Long] = {
    val minV = -(1 << (bits - 1))
    val maxV = (1 << (bits - 1)) - 1
    val span = (maxV - minV + 1) min 1024
    val base = minV max -512
    genSIntValues(n, bits, base, base + span - 1, Seq(0, -1, 1, minV, maxV), new Random(seedBase))
  }

  private def genUInt(n: Int, bits: Int, seedBase: Long): Seq[Long] = {
    val maxV = (1 << bits) - 1
    genUIntValues(n, bits, 0, maxV, Seq(0, 1, maxV, maxV / 2), new Random(seedBase))
  }

  private def genFloat(n: Int, dtName: String, expBits: Int, mantBits: Int, seedBase: Long): Seq[Long] = {
    val rng = new Random(seedBase)
    dtName match {
      case "FP4_E2M1" => genFloatFromPool(n, expBits, mantBits, Seq(-2.0, -1.0, 0.0, 1.0, 2.0), Seq(-2.0, -1.5, -1.0, -0.0, 0.0, 1.0, 1.5, 2.0), rng)
      case _          => genFloatValues(n, expBits, mantBits, Seq(-3.5, -1.0, 0.0, 0.5, 4.0), 8.0, rng)
    }
  }

  private def genBitsForDtype(n: Int, dtName: String, seedBase: Long): Seq[Long] = dtName match {
    case "I4"       => genSInt(n, 4, seedBase)
    case "I8"       => genSInt(n, 8, seedBase)
    case "I16"      => genSInt(n, 16, seedBase)
    case "U4"       => genUInt(n, 4, seedBase)
    case "U8"       => genUInt(n, 8, seedBase)
    case "FP4_E2M1" => genFloat(n, dtName, 2, 1, seedBase)
    case "FP8_E4M3" => genFloat(n, dtName, 4, 3, seedBase)
    case "FP8_E5M2" => genFloat(n, dtName, 5, 2, seedBase)
    case "BF16"     => genFloat(n, dtName, 8, 7, seedBase)
    case other      => throw new IllegalArgumentException(s"Unsupported dtype: $other")
  }

  private def dtFn(dtName: String): () => HardType[Data] = dtName match {
    case "I4"       => () => HardType(I4())
    case "I8"       => () => HardType(I8())
    case "I16"      => () => HardType(I16())
    case "U4"       => () => HardType(U4())
    case "U8"       => () => HardType(U8())
    case "FP4_E2M1" => () => HardType(FP4_E2M1())
    case "FP8_E4M3" => () => HardType(FP8_E4M3())
    case "FP8_E5M2" => () => HardType(FP8_E5M2())
    case "BF16"     => () => HardType(BF16())
    case other      => throw new IllegalArgumentException(s"Unsupported dtype: $other")
  }

  private val allDtypes: Seq[(String, String)] = Seq(
    ("I4", "i4"), ("I8", "i8"), ("I16", "i16"),
    ("U4", "u4"), ("U8", "u8"),
    ("FP4_E2M1", "fp4"), ("FP8_E4M3", "fp8_e4m3"), ("FP8_E5M2", "fp8_e5m2"), ("BF16", "bf16")
  )

  private def runPool1D(cfg: OracleConfig, caseId: String, op: String, dt: String, l: Int, c: Int, k: Int, stride: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genBitsForDtype(l * c, dt, seedBase)
    val lOut = (l - k) / stride + 1
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    if (op == "maxpool1d") {
      simConfig(caseId).compile(MaxPool1DOp(fn(), l, c, k, stride)).doSim { d =>
        yBits = wirePool(d.io.a, d.io.c, d.clockDomain, aBits, c, lOut * c, c, seedBase)
      }
    } else {
      simConfig(caseId).compile(AvgPool1DOp(fn(), l, c, k, stride)).doSim { d =>
        yBits = wirePool(d.io.a, d.io.c, d.clockDomain, aBits, c, lOut * c, c, seedBase)
      }
    }
    writeCaseJson(cfg.outDir, caseId, op, dt, dt, cfg.seed,
      Map("L" -> l, "C" -> c, "K" -> k, "stride" -> stride),
      Seq(("a", Seq(l, c), aBits)),
      Seq(("c", Seq(lOut, c), yBits)))
  }

  private def runPool2D(cfg: OracleConfig, caseId: String, op: String, dt: String, h: Int, w: Int, c: Int, k: Int, stride: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genBitsForDtype(h * w * c, dt, seedBase)
    val hOut = (h - k) / stride + 1
    val wOut = (w - k) / stride + 1
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    if (op == "maxpool2d") {
      simConfig(caseId).compile(MaxPool2DOp(fn(), h, w, c, k, stride)).doSim { d =>
        yBits = wirePool(d.io.a, d.io.c, d.clockDomain, aBits, 1, hOut * wOut * c, c, seedBase)
      }
    } else {
      simConfig(caseId).compile(AvgPool2DOp(fn(), h, w, c, k, stride)).doSim { d =>
        yBits = wirePool(d.io.a, d.io.c, d.clockDomain, aBits, 1, hOut * wOut * c, c, seedBase)
      }
    }
    writeCaseJson(cfg.outDir, caseId, op, dt, dt, cfg.seed,
      Map("H" -> h, "W" -> w, "C" -> c, "K" -> k, "stride" -> stride),
      Seq(("a", Seq(h, w, c), aBits)),
      Seq(("c", Seq(hOut, wOut, c), yBits)))
  }

  private val maxPool1DSpecs: Seq[OracleSpec] =
    allDtypes.map { case (dt, tag) =>
      OracleSpec(s"maxpool1d_${tag}_l6c2_k2s2", "maxpool1d", cfg => runPool1D(cfg, s"maxpool1d_${tag}_l6c2_k2s2", "maxpool1d", dt, 6, 2, 2, 2))
    } ++ Seq(
      OracleSpec("maxpool1d_i8_l6c1_k3s1", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_i8_l6c1_k3s1", "maxpool1d", "I8", 6, 1, 3, 1)),
      OracleSpec("maxpool1d_i8_l7c3_k2s2_res", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_i8_l7c3_k2s2_res", "maxpool1d", "I8", 7, 3, 2, 2)),
      OracleSpec("maxpool1d_i8_l8c4_k4s2", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_i8_l8c4_k4s2", "maxpool1d", "I8", 8, 4, 4, 2)),
      OracleSpec("maxpool1d_fp8_e4m3_l6c1_k3s1", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_fp8_e4m3_l6c1_k3s1", "maxpool1d", "FP8_E4M3", 6, 1, 3, 1)),
      OracleSpec("maxpool1d_fp8_e4m3_l7c3_k2s2_res", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_fp8_e4m3_l7c3_k2s2_res", "maxpool1d", "FP8_E4M3", 7, 3, 2, 2)),
      OracleSpec("maxpool1d_fp8_e4m3_l8c4_k4s2", "maxpool1d", cfg => runPool1D(cfg, "maxpool1d_fp8_e4m3_l8c4_k4s2", "maxpool1d", "FP8_E4M3", 8, 4, 4, 2))
    )

  private val avgPool1DSpecs: Seq[OracleSpec] =
    allDtypes.map { case (dt, tag) =>
      OracleSpec(s"avgpool1d_${tag}_l6c2_k2s2", "avgpool1d", cfg => runPool1D(cfg, s"avgpool1d_${tag}_l6c2_k2s2", "avgpool1d", dt, 6, 2, 2, 2))
    } ++ Seq(
      OracleSpec("avgpool1d_i8_l6c1_k2s1", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_i8_l6c1_k2s1", "avgpool1d", "I8", 6, 1, 2, 1)),
      OracleSpec("avgpool1d_i8_l7c3_k2s2_res", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_i8_l7c3_k2s2_res", "avgpool1d", "I8", 7, 3, 2, 2)),
      OracleSpec("avgpool1d_i8_l8c4_k4s2", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_i8_l8c4_k4s2", "avgpool1d", "I8", 8, 4, 4, 2)),
      OracleSpec("avgpool1d_fp8_e4m3_l6c1_k2s1", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_fp8_e4m3_l6c1_k2s1", "avgpool1d", "FP8_E4M3", 6, 1, 2, 1)),
      OracleSpec("avgpool1d_fp8_e4m3_l7c3_k2s2_res", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_fp8_e4m3_l7c3_k2s2_res", "avgpool1d", "FP8_E4M3", 7, 3, 2, 2)),
      OracleSpec("avgpool1d_fp8_e4m3_l8c4_k4s2", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_fp8_e4m3_l8c4_k4s2", "avgpool1d", "FP8_E4M3", 8, 4, 4, 2)),
      OracleSpec("avgpool1d_i8_l7c2_k3s1", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_i8_l7c2_k3s1", "avgpool1d", "I8", 7, 2, 3, 1)),
      OracleSpec("avgpool1d_u8_l7c2_k3s1", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_u8_l7c2_k3s1", "avgpool1d", "U8", 7, 2, 3, 1)),
      OracleSpec("avgpool1d_bf16_l7c2_k3s1", "avgpool1d", cfg => runPool1D(cfg, "avgpool1d_bf16_l7c2_k3s1", "avgpool1d", "BF16", 7, 2, 3, 1))
    )

  private val maxPool2DSpecs: Seq[OracleSpec] =
    allDtypes.map { case (dt, tag) =>
      OracleSpec(s"maxpool2d_${tag}_4x4c2_k2s2", "maxpool2d", cfg => runPool2D(cfg, s"maxpool2d_${tag}_4x4c2_k2s2", "maxpool2d", dt, 4, 4, 2, 2, 2))
    } ++ Seq(
      OracleSpec("maxpool2d_i8_4x4c1_k3s1", "maxpool2d", cfg => runPool2D(cfg, "maxpool2d_i8_4x4c1_k3s1", "maxpool2d", "I8", 4, 4, 1, 3, 1)),
      OracleSpec("maxpool2d_i8_5x5c2_k2s2_res", "maxpool2d", cfg => runPool2D(cfg, "maxpool2d_i8_5x5c2_k2s2_res", "maxpool2d", "I8", 5, 5, 2, 2, 2)),
      OracleSpec("maxpool2d_fp8_e4m3_4x4c1_k3s1", "maxpool2d", cfg => runPool2D(cfg, "maxpool2d_fp8_e4m3_4x4c1_k3s1", "maxpool2d", "FP8_E4M3", 4, 4, 1, 3, 1)),
      OracleSpec("maxpool2d_fp8_e4m3_5x5c2_k2s2_res", "maxpool2d", cfg => runPool2D(cfg, "maxpool2d_fp8_e4m3_5x5c2_k2s2_res", "maxpool2d", "FP8_E4M3", 5, 5, 2, 2, 2))
    )

  private val avgPool2DSpecs: Seq[OracleSpec] =
    allDtypes.map { case (dt, tag) =>
      OracleSpec(s"avgpool2d_${tag}_4x4c2_k2s2", "avgpool2d", cfg => runPool2D(cfg, s"avgpool2d_${tag}_4x4c2_k2s2", "avgpool2d", dt, 4, 4, 2, 2, 2))
    } ++ Seq(
      OracleSpec("avgpool2d_i8_4x4c1_k2s1", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_i8_4x4c1_k2s1", "avgpool2d", "I8", 4, 4, 1, 2, 1)),
      OracleSpec("avgpool2d_i8_5x5c2_k2s2_res", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_i8_5x5c2_k2s2_res", "avgpool2d", "I8", 5, 5, 2, 2, 2)),
      OracleSpec("avgpool2d_fp8_e4m3_4x4c1_k2s1", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_fp8_e4m3_4x4c1_k2s1", "avgpool2d", "FP8_E4M3", 4, 4, 1, 2, 1)),
      OracleSpec("avgpool2d_fp8_e4m3_5x5c2_k2s2_res", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_fp8_e4m3_5x5c2_k2s2_res", "avgpool2d", "FP8_E4M3", 5, 5, 2, 2, 2)),
      OracleSpec("avgpool2d_i8_5x5c2_k3s1", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_i8_5x5c2_k3s1", "avgpool2d", "I8", 5, 5, 2, 3, 1)),
      OracleSpec("avgpool2d_u8_5x5c2_k3s1", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_u8_5x5c2_k3s1", "avgpool2d", "U8", 5, 5, 2, 3, 1)),
      OracleSpec("avgpool2d_bf16_5x5c2_k3s1", "avgpool2d", cfg => runPool2D(cfg, "avgpool2d_bf16_5x5c2_k3s1", "avgpool2d", "BF16", 5, 5, 2, 3, 1))
    )

  val specs: Seq[OracleSpec] = maxPool1DSpecs ++ avgPool1DSpecs ++ maxPool2DSpecs ++ avgPool2DSpecs
}
