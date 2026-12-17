// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package examples.Mnist

import spinal.core._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes._
import spinalML.engine.{EngineConfig, FoldedLayerParams}
import spinalML.examples.Mnistw4a8Weights
import spinalML.nn._

/**
 * Tang Primer 20K MNIST W4A8 Accelerator using the bounded-area `GemmFolded` engine
 * with on-chip BSRAM (`--board tang-primer-20k`, 64-bit AXI4, no external DDR3 required).
 *
 * Uses a single time-multiplexed `GemmEngine` (`macN=4, macK=4`) + `AddrGen2D` +
 * `PostQuant` + `VectorSfuCore` so LUT count stays bounded regardless of layer depth.
 *
 * Build bitstream:
 * {{{
 * python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k
 * }}}
 */
case class Model(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4),
  override val engineConfig: EngineConfig = EngineConfig.tang20kCompact
) extends Accelerator(
  dataType = I8(),
  inputShape = Seq(28, 28, 1),
  modelSpec = Model.spec,
  axiConfig = axiConfig,
  engineConfig = engineConfig,
  foldedParams = Model.defaultParams
)

object Model {
  val spec: Seq[LayerSpec] = Seq(
    Conv2D(inChannels = 1, outChannels = 2, kernelSize = 5, customWeightType = Some(I4())),
    ReLU(),
    MaxPool2D(poolSize = 2, stride = 2),
    Flatten(),
    Linear(inFeatures = 288, outFeatures = 10, customWeightType = Some(I4()))
  )

  val defaultParams: Map[Int, FoldedLayerParams] = Map(
    0 -> FoldedLayerParams(
      weightsInt = Mnistw4a8Weights.convWq.flatten,
      biasesInt = Mnistw4a8Weights.convBq,
      scaleMuls = Seq(1536, 1536),
      shift = 9,
      isW4 = true
    ),
    4 -> FoldedLayerParams(
      weightsInt = Seq.fill(10 * 288)(1),
      biasesInt = Seq.fill(10)(0),
      scaleMuls = Seq.fill(10)(140),
      shift = 10,
      isW4 = true
    )
  )
}
