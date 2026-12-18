// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.attention.ClassicalAttentionHW
import spinalML.dtypes._
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** ClassicalAttentionHW (single-head, multi-head, and wXaY quantized) RTL oracle trace generators. */
object AttentionOracle {

  private def transposeRowMajor(flat: Seq[Long], rows: Int, cols: Int): Seq[Long] =
    for (c <- 0 until cols; r <- 0 until rows) yield flat(r * cols + c)

  private def floatPool(expBits: Int, mantBits: Int, n: Int, seed: Long, pool: Seq[Double]): Seq[Long] = {
    val rng = new Random(seed)
    Seq.fill(n)(pool(rng.nextInt(pool.length))).map(encodeFloatBits(expBits, mantBits, _))
  }

  private def sintPool(bits: Int, n: Int, seed: Long, lo: Int, hi: Int): Seq[Long] = {
    val rng = new Random(seed)
    Seq.fill(n)(lo + rng.nextInt(hi - lo + 1)).map(encodeSIntBits(_, bits))
  }

  private def runAttentionCore[T <: Data, TW <: Data](
    cfg: OracleConfig,
    caseId: String,
    actDtype: String,
    weightDtype: String,
    actFn: () => HardType[T],
    wFn: () => HardType[TW],
    seqLen: Int,
    embedDim: Int,
    numHeads: Int,
    xLanes: Int,
    projLanes: Int,
    weightScales: Seq[Double],
    xBits: Seq[Long],
    wqBits: Seq[Long],
    wkBits: Seq[Long],
    wvBits: Seq[Long],
    woBits: Seq[Long]
  ): Unit = {
    val seedBase = cfg.seed ^ caseId.hashCode.toLong
    val wqCol = transposeRowMajor(wqBits, embedDim, embedDim)
    val wkCol = transposeRowMajor(wkBits, embedDim, embedDim)
    val wvCol = transposeRowMajor(wvBits, embedDim, embedDim)
    val woCol = transposeRowMajor(woBits, embedDim, embedDim)
    var yBits = Seq.empty[Long]

    simConfig(caseId)
      .compile(ClassicalAttentionHW(actFn(), wFn(), actFn(), seqLen, embedDim, numHeads, xLanes, embedDim, projLanes, weightScales))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.x.stream.valid #= false
        dut.io.wq.stream.valid #= false
        dut.io.wk.stream.valid #= false
        dut.io.wv.stream.valid #= false
        dut.io.wo.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvWq = fork { driveTensor(dut.io.wq, dut.clockDomain, wqCol, embedDim, new Random(seedBase ^ 0x11L)) }
        val drvWk = fork { driveTensor(dut.io.wk, dut.clockDomain, wkCol, embedDim, new Random(seedBase ^ 0x22L)) }
        val drvWv = fork { driveTensor(dut.io.wv, dut.clockDomain, wvCol, embedDim, new Random(seedBase ^ 0x33L)) }
        val drvWo = fork { driveTensor(dut.io.wo, dut.clockDomain, woCol, embedDim, new Random(seedBase ^ 0x44L)) }
        val drvX  = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, xLanes, new Random(seedBase ^ 0x55L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, seqLen * embedDim, 1, new Random(seedBase ^ 0x66L), timeoutCycles = 100000)
        drvWq.join(); drvWk.join(); drvWv.join(); drvWo.join(); drvX.join()
      }

    writeCaseJson(cfg.outDir, caseId, "attention", actDtype, actDtype, cfg.seed,
      Map(
        "seqLen" -> seqLen,
        "embedDim" -> embedDim,
        "numHeads" -> numHeads,
        "xLanes" -> xLanes,
        "projLanes" -> projLanes,
        "weight_dtype" -> weightDtype,
        "weight_scales" -> weightScales
      ),
      Seq(
        ("x", Seq(seqLen, embedDim), xBits),
        ("wq", Seq(embedDim, embedDim), wqBits),
        ("wk", Seq(embedDim, embedDim), wkBits),
        ("wv", Seq(embedDim, embedDim), wvBits),
        ("wo", Seq(embedDim, embedDim), woBits)
      ),
      Seq(("y", Seq(seqLen, embedDim), yBits)))
  }

  private def runFloatAttn(
    cfg: OracleConfig, caseId: String, dt: String, expBits: Int, mantBits: Int, fn: () => HardType[FloatML],
    seqLen: Int, embedDim: Int, numHeads: Int, xLanes: Int, projLanes: Int,
    pool: Seq[Double] = Seq(-1.0, -0.5, 0.0, 0.5, 1.0)
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val ww = embedDim * embedDim
    runAttentionCore(cfg, caseId, dt, dt, fn, fn, seqLen, embedDim, numHeads, xLanes, projLanes, Seq(1.0),
      floatPool(expBits, mantBits, seqLen * embedDim, sb ^ 1L, pool),
      floatPool(expBits, mantBits, ww, sb ^ 2L, pool),
      floatPool(expBits, mantBits, ww, sb ^ 3L, pool),
      floatPool(expBits, mantBits, ww, sb ^ 4L, pool),
      floatPool(expBits, mantBits, ww, sb ^ 5L, pool))
  }

  private def runQuantAttn(
    cfg: OracleConfig, caseId: String,
    actDt: String, expBits: Int, mantBits: Int, actFn: () => HardType[FloatML],
    wDt: String, wBits: Int, wFn: () => HardType[SInt], wLo: Int, wHi: Int,
    seqLen: Int, embedDim: Int, numHeads: Int, xLanes: Int, projLanes: Int,
    scales: Seq[Double]
  ): Unit = {
    val sb = cfg.seed ^ caseId.hashCode.toLong
    val ww = embedDim * embedDim
    val xPool = Seq(-1.0, -0.5, 0.0, 0.5, 1.0)
    runAttentionCore(cfg, caseId, actDt, wDt, actFn, wFn, seqLen, embedDim, numHeads, xLanes, projLanes, scales,
      floatPool(expBits, mantBits, seqLen * embedDim, sb ^ 1L, xPool),
      sintPool(wBits, ww, sb ^ 2L, wLo, wHi),
      sintPool(wBits, ww, sb ^ 3L, wLo, wHi),
      sintPool(wBits, ww, sb ^ 4L, wLo, wHi),
      sintPool(wBits, ww, sb ^ 5L, wLo, wHi))
  }

  val specs: Seq[OracleSpec] = Seq(
    // Single-head across all 4 FloatML dtypes
    OracleSpec("attn_fp4_1h", "attention", cfg => runFloatAttn(cfg, "attn_fp4_1h", "FP4_E2M1", 2, 1, () => FP4_E2M1(), 2, 2, 1, 2, 2, Seq(-1.0, 0.0, 1.0))),
    OracleSpec("attn_fp8_e4m3_1h", "attention", cfg => runFloatAttn(cfg, "attn_fp8_e4m3_1h", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 2, 2, 1, 2, 2)),
    OracleSpec("attn_fp8_e5m2_1h", "attention", cfg => runFloatAttn(cfg, "attn_fp8_e5m2_1h", "FP8_E5M2", 5, 2, () => FP8_E5M2(), 2, 2, 1, 2, 2)),
    OracleSpec("attn_bf16_1h", "attention", cfg => runFloatAttn(cfg, "attn_bf16_1h", "BF16", 8, 7, () => BF16(), 2, 2, 1, 2, 2)),

    // Multi-head + sub-embedDim xLanes/projLanes variations on FP8_E4M3 and BF16
    OracleSpec("attn_fp8_e4m3_2h", "attention", cfg => runFloatAttn(cfg, "attn_fp8_e4m3_2h", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 4, 4, Seq(-0.5, 0.0, 0.5, 1.0))),
    OracleSpec("attn_fp8_e4m3_2h_pl2", "attention", cfg => runFloatAttn(cfg, "attn_fp8_e4m3_2h_pl2", "FP8_E4M3", 4, 3, () => FP8_E4M3(), 3, 4, 2, 2, 2, Seq(-0.5, 0.0, 0.5, 1.0))),
    OracleSpec("attn_bf16_2h", "attention", cfg => runFloatAttn(cfg, "attn_bf16_2h", "BF16", 8, 7, () => BF16(), 3, 4, 2, 4, 4)),
    OracleSpec("attn_bf16_2h_pl2", "attention", cfg => runFloatAttn(cfg, "attn_bf16_2h_pl2", "BF16", 8, 7, () => BF16(), 2, 4, 2, 4, 2)),

    // Weight-only quantization (wXaY): per-tensor and per-channel scales
    OracleSpec("attn_w4a8_1h_sc", "attention", cfg => runQuantAttn(cfg, "attn_w4a8_1h_sc", "FP8_E4M3", 4, 3, () => FP8_E4M3(), "I4", 4, () => I4(), -3, 3, 2, 2, 1, 2, 2, Seq(0.5))),
    OracleSpec("attn_w8a16_2h_pc", "attention", cfg => runQuantAttn(cfg, "attn_w8a16_2h_pc", "BF16", 8, 7, () => BF16(), "I8", 8, () => I8(), -4, 4, 2, 4, 2, 4, 4, Seq(0.25, -0.5, 0.5, 0.125)))
  )
}
