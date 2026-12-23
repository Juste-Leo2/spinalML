// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package examples.BenchFolded250K

import spinal.core._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes._
import spinalML.engine.EngineConfig
import spinalML.nn._

/**
 * Hardware verification benchmark (~250 KiB I8 weights in DDR3, compact SRAM_A).
 *
 * Exercises:
 *  - Conv2D (multi-M tiling: 36 > 32) + fused ReLU + MaxPool2D + Flatten
 *  - Multi-tile Linear layers (multi-N & multi-K tiling)
 *  - Residual skip Add across 2x Linear(256, 256)
 *  - Runtime weights.bin loading from DDR3 at default 115200 baud (~22 s)
 *
 * Build bitstream:
 *   python cli/main.py build examples/BenchFolded250K/Model.scala --board tang-primer-20k-ddr3
 */
case class Model(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4),
  override val engineConfig: EngineConfig = EngineConfig.GemmFolded.tang20kCompact
) extends Accelerator(
  dataType = I8(),
  inputShape = Model.inputShape,
  modelGraph = Some(Model.graph),
  axiConfig = axiConfig,
  engineConfig = engineConfig
)

object Model {
  val inputShape: Seq[Int] = Seq(8, 8, 4)

  val graph: DagGraph = DagGraph(inputShape) { x =>
    val h = x
      .conv2d(outChannels = 16, kernelSize = 3)
      .relu()
      .maxPool2d(poolSize = 2, stride = 2)
      .flatten()
      .linear(outFeatures = 256)
      .relu()
    val branch = h.linear(outFeatures = 256).relu().linear(outFeatures = 256)
    (h + branch).linear(outFeatures = 256).relu().linear(outFeatures = 16)
  }

  val spec: Seq[LayerSpec] = graph.layers
}
