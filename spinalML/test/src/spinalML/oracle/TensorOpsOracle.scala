// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinalML.dtypes._
import spinalML.ops._
import spinalML.oracle.OracleHarness._
import spinalML.tensors.Tensor

import scala.util.Random

/** Tensor shape, indexing, slicing, concatenation, repacking, and im2col/seq2col oracle generators. */
object TensorOpsOracle {

  case class OracleReshapeComp[T <: Data](dataType: HardType[T], inShape: Seq[Int], outShape: Seq[Int], lanes: Int) extends Component {
    val io = new Bundle {
      val a = slave(Tensor(dataType, inShape, lanes))
      val c = master(Tensor(dataType, outShape, lanes))
    }
    io.c <> reshape(io.a, outShape)
  }

  case class OracleFlattenComp[T <: Data](dataType: HardType[T], inShape: Seq[Int], lanes: Int) extends Component {
    val io = new Bundle {
      val a = slave(Tensor(dataType, inShape, lanes))
      val c = master(Tensor(dataType, Seq(inShape.product), lanes))
    }
    io.c <> flatten(io.a)
  }

  case class OracleConcatAxis1Comp[T <: Data](dataType: HardType[T], shapeA: Seq[Int], shapeB: Seq[Int], lanes: Int) extends Component {
    val outShape = shapeA.updated(1, shapeA(1) + shapeB(1))
    val io = new Bundle {
      val a = slave(Tensor(dataType, shapeA, lanes))
      val b = slave(Tensor(dataType, shapeB, lanes))
      val c = master(Tensor(dataType, outShape, lanes * 2))
    }
    io.c <> concatenate(io.a, io.b, axis = 1)
  }

  private def genRoutingBits(n: Int, dtName: String, rng: Random): Seq[Long] = dtName match {
    case "I8"       => genSIntValues(n, 8, -128, 127, Seq(-128, -1, 0, 1, 127, -42, 42), rng)
    case "FP8_E4M3" => genFloatValues(n, 4, 3, Seq(-2.5, -1.0, 0.0, 0.5, 3.25), 16.0, rng)
    case "BF16"     => genFloatValues(n, 8, 7, Seq(-4.5, -0.25, 0.0, 1.5, 12.25), 32.0, rng)
    case other      => throw new IllegalArgumentException(s"Unsupported routing dtype: $other")
  }

  private def dtFn(dtName: String): () => HardType[Data] = dtName match {
    case "I8"       => () => HardType(I8())
    case "FP8_E4M3" => () => HardType(FP8_E4M3())
    case "BF16"     => () => HardType(BF16())
    case other      => throw new IllegalArgumentException(s"Unsupported routing dtype: $other")
  }

  private def wireUnary[T <: Data](a: Tensor[T], c: Tensor[T], cd: ClockDomain, inBits: Seq[Long], inLanes: Int, outElems: Int, outLanes: Int, seedBase: Long): Seq[Long] = {
    cd.forkStimulus(10)
    a.stream.valid #= false
    c.stream.ready #= false
    cd.waitSampling(3)
    val drv = fork { driveTensor(a, cd, inBits, inLanes, new Random(seedBase ^ 0x11L)) }
    val out = collectTensor(c, cd, outElems, outLanes, new Random(seedBase ^ 0x22L))
    drv.join()
    out
  }

  private def runTranspose(cfg: OracleConfig, caseId: String, dt: String, m: Int, n: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(m * n, dt, new Random(seedBase))
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(TransposeOp(fn(), m, n, 1)).doSim { d =>
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, 1, m * n, 1, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "transpose", dt, dt, cfg.seed,
      Map("M" -> m, "N" -> n),
      Seq(("a", Seq(m, n), aBits)),
      Seq(("c", Seq(n, m), yBits)))
  }

  private def runSlice(cfg: OracleConfig, caseId: String, dt: String, shape: Seq[Int], lanes: Int, axis: Int, start: Int, end: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(shape.product, dt, new Random(seedBase))
    val outShape = shape.updated(axis, end - start)
    val outLanes = if (axis == 1) end - start else lanes
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    if (axis == 0) {
      simConfig(caseId).compile(SliceAxis0Op(fn(), shape, lanes, start, end)).doSim { d =>
        yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, lanes, outShape.product, outLanes, seedBase)
      }
    } else {
      simConfig(caseId).compile(SliceAxis1Op(fn(), shape, lanes, start, end)).doSim { d =>
        yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, lanes, outShape.product, outLanes, seedBase)
      }
    }
    writeCaseJson(cfg.outDir, caseId, "slice", dt, dt, cfg.seed,
      Map("axis" -> axis, "start" -> start, "end" -> end, "lanes" -> lanes),
      Seq(("a", shape, aBits)),
      Seq(("c", outShape, yBits)))
  }

  private def runConcat(cfg: OracleConfig, caseId: String, dt: String, shapeA: Seq[Int], shapeB: Seq[Int], lanes: Int, axis: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val rng = new Random(seedBase)
    val aBits = genRoutingBits(shapeA.product, dt, rng)
    val bBits = genRoutingBits(shapeB.product, dt, rng)
    val outShape = shapeA.updated(axis, shapeA(axis) + shapeB(axis))
    val outLanes = if (axis == 1) lanes * 2 else lanes
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)

    def simConcat(a: Tensor[Data], b: Tensor[Data], c: Tensor[Data], cd: ClockDomain): Seq[Long] = {
      cd.forkStimulus(10)
      a.stream.valid #= false
      b.stream.valid #= false
      c.stream.ready #= false
      cd.waitSampling(3)
      val drvA = fork { driveTensor(a, cd, aBits, lanes, new Random(seedBase ^ 0x11L)) }
      val drvB = fork { driveTensor(b, cd, bBits, lanes, new Random(seedBase ^ 0x22L)) }
      val out = collectTensor(c, cd, outShape.product, outLanes, new Random(seedBase ^ 0x33L))
      drvA.join()
      drvB.join()
      out
    }

    if (axis == 0) {
      simConfig(caseId).compile(ConcatenateAxis0Op(fn(), shapeA, shapeB, lanes)).doSim { d =>
        yBits = simConcat(d.io.a, d.io.b, d.io.c, d.clockDomain)
      }
    } else {
      simConfig(caseId).compile(OracleConcatAxis1Comp(fn(), shapeA, shapeB, lanes)).doSim { d =>
        yBits = simConcat(d.io.a, d.io.b, d.io.c, d.clockDomain)
      }
    }
    writeCaseJson(cfg.outDir, caseId, "concat", dt, dt, cfg.seed,
      Map("axis" -> axis, "lanes" -> lanes),
      Seq(("a", shapeA, aBits), ("b", shapeB, bBits)),
      Seq(("c", outShape, yBits)))
  }

  private def runReshape(cfg: OracleConfig, caseId: String, dt: String, inShape: Seq[Int], outShape: Seq[Int], lanes: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(inShape.product, dt, new Random(seedBase))
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(OracleReshapeComp(fn(), inShape, outShape, lanes)).doSim { d =>
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, lanes, outShape.product, lanes, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "reshape", dt, dt, cfg.seed,
      Map("lanes" -> lanes),
      Seq(("a", inShape, aBits)),
      Seq(("c", outShape, yBits)))
  }

  private def runFlatten(cfg: OracleConfig, caseId: String, dt: String, inShape: Seq[Int], lanes: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(inShape.product, dt, new Random(seedBase))
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(OracleFlattenComp(fn(), inShape, lanes)).doSim { d =>
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, lanes, inShape.product, lanes, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "flatten", dt, dt, cfg.seed,
      Map("lanes" -> lanes),
      Seq(("a", inShape, aBits)),
      Seq(("c", Seq(inShape.product), yBits)))
  }

  private def runRepack(cfg: OracleConfig, caseId: String, dt: String, n: Int, lanesIn: Int, lanesOut: Int, withFlush: Boolean): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(n, dt, new Random(seedBase))
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(RepackOp(fn(), Seq(n), lanesIn, lanesOut, withFlush = withFlush)).doSim { d =>
      d.io.reArm #= false
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, lanesIn, n, lanesOut, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "repack", dt, dt, cfg.seed,
      Map("lanes_in" -> lanesIn, "lanes_out" -> lanesOut, "with_flush" -> withFlush),
      Seq(("a", Seq(n), aBits)),
      Seq(("c", Seq(n), yBits)))
  }

  private def runIm2Col(cfg: OracleConfig, caseId: String, dt: String, h: Int, w: Int, c: Int, k: Int, inLanes: Int, outLanes: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(h * w * c, dt, new Random(seedBase))
    val hOut = h - k + 1
    val wOut = w - k + 1
    val winSize = k * k * c
    val outShape = Seq(hOut * wOut, winSize)
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(Im2ColOp(fn(), h, w, c, k, outLanes, inLanes)).doSim { d =>
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, inLanes, outShape.product, outLanes, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "im2col", dt, dt, cfg.seed,
      Map("H" -> h, "W" -> w, "C" -> c, "K" -> k, "in_lanes" -> inLanes, "out_lanes" -> outLanes),
      Seq(("a", Seq(h, w, c), aBits)),
      Seq(("c", outShape, yBits)))
  }

  private def runSeq2Col(cfg: OracleConfig, caseId: String, dt: String, l: Int, c: Int, k: Int, inLanes: Int, outLanes: Int): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val aBits = genRoutingBits(l * c, dt, new Random(seedBase))
    val lOut = l - k + 1
    val winSize = k * c
    val outShape = Seq(lOut, winSize)
    var yBits = Seq.empty[Long]
    val fn = dtFn(dt)
    simConfig(caseId).compile(Seq2ColOp(fn(), l, c, k, outLanes, inLanes)).doSim { d =>
      yBits = wireUnary(d.io.a, d.io.c, d.clockDomain, aBits, inLanes, outShape.product, outLanes, seedBase)
    }
    writeCaseJson(cfg.outDir, caseId, "seq2col", dt, dt, cfg.seed,
      Map("L" -> l, "C" -> c, "K" -> k, "in_lanes" -> inLanes, "out_lanes" -> outLanes),
      Seq(("a", Seq(l, c), aBits)),
      Seq(("c", outShape, yBits)))
  }

  val specs: Seq[OracleSpec] = Seq(
    OracleSpec("transpose_i8_3x4", "transpose", cfg => runTranspose(cfg, "transpose_i8_3x4", "I8", 3, 4)),
    OracleSpec("transpose_i8_5x2", "transpose", cfg => runTranspose(cfg, "transpose_i8_5x2", "I8", 5, 2)),
    OracleSpec("transpose_fp8_e4m3_4x3", "transpose", cfg => runTranspose(cfg, "transpose_fp8_e4m3_4x3", "FP8_E4M3", 4, 3)),
    OracleSpec("transpose_bf16_2x3", "transpose", cfg => runTranspose(cfg, "transpose_bf16_2x3", "BF16", 2, 3)),

    OracleSpec("slice0_i8_4x4_l2", "slice", cfg => runSlice(cfg, "slice0_i8_4x4_l2", "I8", Seq(4, 4), 2, 0, 1, 3)),
    OracleSpec("slice0_fp8_e4m3_5x4_l4", "slice", cfg => runSlice(cfg, "slice0_fp8_e4m3_5x4_l4", "FP8_E4M3", Seq(5, 4), 4, 0, 1, 4)),
    OracleSpec("slice1_i8_4x4_l4", "slice", cfg => runSlice(cfg, "slice1_i8_4x4_l4", "I8", Seq(4, 4), 4, 1, 1, 3)),
    OracleSpec("slice1_fp8_e4m3_3x4_l4", "slice", cfg => runSlice(cfg, "slice1_fp8_e4m3_3x4_l4", "FP8_E4M3", Seq(3, 4), 4, 1, 0, 2)),

    OracleSpec("concat0_i8_2x4_3x4_l2", "concat", cfg => runConcat(cfg, "concat0_i8_2x4_3x4_l2", "I8", Seq(2, 4), Seq(3, 4), 2, 0)),
    OracleSpec("concat0_fp8_e4m3_3x4_2x4_l4", "concat", cfg => runConcat(cfg, "concat0_fp8_e4m3_3x4_2x4_l4", "FP8_E4M3", Seq(3, 4), Seq(2, 4), 4, 0)),
    OracleSpec("concat1_i8_3x2_l2", "concat", cfg => runConcat(cfg, "concat1_i8_3x2_l2", "I8", Seq(3, 2), Seq(3, 2), 2, 1)),
    OracleSpec("concat1_fp8_e4m3_4x2_l2", "concat", cfg => runConcat(cfg, "concat1_fp8_e4m3_4x2_l2", "FP8_E4M3", Seq(4, 2), Seq(4, 2), 2, 1)),

    OracleSpec("reshape_i8_2x6_to_3x4_l2", "reshape", cfg => runReshape(cfg, "reshape_i8_2x6_to_3x4_l2", "I8", Seq(2, 6), Seq(3, 4), 2)),
    OracleSpec("reshape_fp8_e4m3_3x4_to_2x2x3_l4", "reshape", cfg => runReshape(cfg, "reshape_fp8_e4m3_3x4_to_2x2x3_l4", "FP8_E4M3", Seq(3, 4), Seq(2, 2, 3), 4)),

    OracleSpec("flatten_i8_2x3x4_l4", "flatten", cfg => runFlatten(cfg, "flatten_i8_2x3x4_l4", "I8", Seq(2, 3, 4), 4)),
    OracleSpec("flatten_fp8_e4m3_2x4_l2", "flatten", cfg => runFlatten(cfg, "flatten_fp8_e4m3_2x4_l2", "FP8_E4M3", Seq(2, 4), 2)),

    OracleSpec("repack_i8_1to4", "repack", cfg => runRepack(cfg, "repack_i8_1to4", "I8", 12, 1, 4, withFlush = false)),
    OracleSpec("repack_i8_4to2_flush", "repack", cfg => runRepack(cfg, "repack_i8_4to2_flush", "I8", 12, 4, 2, withFlush = true)),
    OracleSpec("repack_fp8_e4m3_2to4_flush", "repack", cfg => runRepack(cfg, "repack_fp8_e4m3_2to4_flush", "FP8_E4M3", 12, 2, 4, withFlush = true)),
    OracleSpec("repack_bf16_4to1", "repack", cfg => runRepack(cfg, "repack_bf16_4to1", "BF16", 8, 4, 1, withFlush = false)),

    OracleSpec("im2col_i8_4x4c2_k2_o4_i1", "im2col", cfg => runIm2Col(cfg, "im2col_i8_4x4c2_k2_o4_i1", "I8", 4, 4, 2, 2, 1, 4)),
    OracleSpec("im2col_i8_5x5c1_k3_o3_i1", "im2col", cfg => runIm2Col(cfg, "im2col_i8_5x5c1_k3_o3_i1", "I8", 5, 5, 1, 3, 1, 3)),
    OracleSpec("im2col_fp8_e4m3_4x4c2_k2_o4_i2", "im2col", cfg => runIm2Col(cfg, "im2col_fp8_e4m3_4x4c2_k2_o4_i2", "FP8_E4M3", 4, 4, 2, 2, 2, 4)),
    OracleSpec("im2col_bf16_4x4c1_k2_o4_i1", "im2col", cfg => runIm2Col(cfg, "im2col_bf16_4x4c1_k2_o4_i1", "BF16", 4, 4, 1, 2, 1, 4)),

    OracleSpec("seq2col_i8_l6c2_k3_o3_i1", "seq2col", cfg => runSeq2Col(cfg, "seq2col_i8_l6c2_k3_o3_i1", "I8", 6, 2, 3, 1, 3)),
    OracleSpec("seq2col_i8_l5c3_k2_o6_i3", "seq2col", cfg => runSeq2Col(cfg, "seq2col_i8_l5c3_k2_o6_i3", "I8", 5, 3, 2, 3, 6)),
    OracleSpec("seq2col_fp8_e4m3_l6c2_k3_o6_i2", "seq2col", cfg => runSeq2Col(cfg, "seq2col_fp8_e4m3_l6c2_k3_o6_i2", "FP8_E4M3", 6, 2, 3, 2, 6)),
    OracleSpec("seq2col_bf16_l5c2_k2_o4_i1", "seq2col", cfg => runSeq2Col(cfg, "seq2col_bf16_l5c2_k2_o4_i1", "BF16", 5, 2, 2, 1, 4))
  )
}
