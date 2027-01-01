// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core.isPow2
import spinalML.RoundingMode
import spinalML.RoundingConfig
import spinalML.dsp.DspConfig

/** Execution engine architecture selector exposed through [[EngineConfig]]. */
sealed trait EngineMode
object EngineMode {
  /** Per-layer spatial streaming dataflow (`Sequential`). */
  case object Dataflow extends EngineMode
  /** Bounded-area time-multiplexed GEMM + Vector/SFU engine (`GemmFoldedEngine`). */
  case object GemmFolded extends EngineMode
}

/**
 * Hardware sizing and execution profile for spinalML accelerators.
 *
 * Keeps model definition (`Seq[LayerSpec]` / `DagDSL`) purely declarative while
 * bounding spatial LUT/DSP/BSRAM cost via `(macN, macK, vecLanes, tileMax)`.
 */
case class EngineConfig(
  mode: EngineMode = EngineMode.Dataflow,
  macN: Int = 4,
  macK: Int = 4,
  vecLanes: Int = 1,
  tileMax: (Int, Int, Int) = (32, 32, 64),
  onChipSramBudgetBytes: Int = 32768,
  numEngines: Int = 1,
  pruneUnusedOps: Boolean = true,
  rounding: RoundingMode = RoundingConfig.current,
  dspConfig: DspConfig = DspConfig.default,
  spatialTiling: Boolean = true,
  streamInstrFromDdr: Option[Boolean] = None,
  useBramBiasMul: Option[Boolean] = None
) {
  require(macN >= 1, s"EngineConfig: macN=$macN must be >= 1")
  require(macK >= 1 && isPow2(macK), s"EngineConfig: macK=$macK must be a power of 2")
  require(vecLanes >= 1 && isPow2(vecLanes) && macK % vecLanes == 0,
    s"EngineConfig: vecLanes=$vecLanes must be a power of 2 dividing macK=$macK")
  require(tileMax._1 >= 1 && tileMax._2 >= 1 && tileMax._3 >= 1,
    s"EngineConfig: tileMax=$tileMax dimensions must all be >= 1")
  require(onChipSramBudgetBytes >= 1024, "EngineConfig: onChipSramBudgetBytes must be >= 1024")
  require(numEngines >= 1, "EngineConfig: numEngines must be >= 1")

  def maxTileM: Int = tileMax._1
  def maxTileN: Int = tileMax._2
  def maxTileK: Int = tileMax._3
  def maxChunksK: Int = (maxTileK + macK - 1) / macK
  def maxNGrps: Int   = (maxTileN + macN - 1) / macN

  def toGemmConfig(pipelineTree: Boolean = true): GemmEngineConfig = GemmEngineConfig(
    macN = macN,
    macK = macK,
    outLanes = vecLanes,
    maxTileM = maxTileM,
    maxTileN = maxTileN,
    maxTileK = maxTileK,
    pipelineTree = pipelineTree,
    dspConfig = dspConfig
  )
}

object EngineConfig {
  /** Spatial per-layer streaming dataflow mode (`Sequential`). */
  val dataflow: EngineConfig = EngineConfig(mode = EngineMode.Dataflow)

  /** Time-multiplexed bounded-area GEMM + Vector/SFU engine (`GemmFoldedEngine`). */
  object GemmFolded {
    def apply(
      macN: Int = 4,
      macK: Int = 4,
      vecLanes: Int = 1,
      tileMax: (Int, Int, Int) = (32, 32, 64),
      onChipSramBudgetBytes: Int = 32768,
      numEngines: Int = 1,
      pruneUnusedOps: Boolean = true,
      rounding: RoundingMode = RoundingConfig.current,
      dspConfig: DspConfig = DspConfig.default,
      spatialTiling: Boolean = true,
      streamInstrFromDdr: Option[Boolean] = None,
      useBramBiasMul: Option[Boolean] = None
    ): EngineConfig = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = macN,
      macK = macK,
      vecLanes = vecLanes,
      tileMax = tileMax,
      onChipSramBudgetBytes = onChipSramBudgetBytes,
      numEngines = numEngines,
      pruneUnusedOps = pruneUnusedOps,
      rounding = rounding,
      dspConfig = dspConfig,
      spatialTiling = spatialTiling,
      streamInstrFromDdr = streamInstrFromDdr,
      useBramBiasMul = useBramBiasMul
    )

    /** Minimal GW2A-18 (Tang Primer 20K) preset: 16 MACs/cycle, 24 KiB on-chip SRAM. */
    val tang20kCompact: EngineConfig = apply(
      macN = 4,
      macK = 4,
      vecLanes = 1,
      tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 24576,
      numEngines = 1
    )

    /** Balanced GW2A-18 (Tang Primer 20K) preset: 32 MACs/cycle, 2-lane VPU, 32 KiB on-chip SRAM. */
    val tang20kFast: EngineConfig = apply(
      macN = 4,
      macK = 8,
      vecLanes = 2,
      tileMax = (32, 32, 64),
      onChipSramBudgetBytes = 32768,
      numEngines = 1
    )
  }
}
