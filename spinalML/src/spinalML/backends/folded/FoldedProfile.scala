// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

/** Per-layer weights, biases, and quantization parameters consumed by [[FoldedPlanner]]. */
case class FoldedLayerParams(
  weightsInt: Seq[Int] = Seq.empty,          // [outN, K] row-major (Conv2D: [outC, kH*kW*inC])
  weightsDouble: Seq[Double] = Seq.empty,    // [outN, K] row-major for FloatML engines
  biasesInt: Seq[Int] = Seq.empty,           // [outN]
  biasesDouble: Seq[Double] = Seq.empty,     // [outN]
  scaleMuls: Seq[Int] = Seq.empty,           // [outN] or length-1 broadcast
  scaleDoubles: Seq[Double] = Seq.empty,     // [outN] or length-1 broadcast (Float)
  shift: Int = 0,
  zpOut: Int = 0,
  isW4: Boolean = false,
  gammaDouble: Seq[Double] = Seq.empty,      // LayerNorm1D gamma
  betaDouble: Seq[Double] = Seq.empty,       // LayerNorm1D beta
  gammaInt: Seq[Int] = Seq.empty,
  betaInt: Seq[Int] = Seq.empty
)

/** Elaboration-time hardware sizing and active feature profile derived by [[FoldedPlanner]]. */
case class FoldedHwProfile(
  engineCfg: EngineConfig,
  elemBits: Int,
  accBits: Int,
  isFloat: Boolean,
  expBits: Int,
  mantBits: Int,
  wStorageBits: Int,
  sramAWords: Int,
  maxBiasEntries: Int,
  maxRowElems: Int,
  maxRows: Int,
  maxLogWindow: Int,
  addrCfg: AddrGen2DConfig,
  postQuantCfg: PostQuantConfig,
  vecCfg: VectorSfuCoreConfig,
  needW4: Boolean,
  needVpu: Boolean,
  needPool2d: Boolean,
  needCompact: Boolean,
  needSpillDma: Boolean,
  needBiasScaleLoad: Boolean,
  needLnParamLoad: Boolean
)
