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
  override val engineConfig: EngineConfig = EngineConfig.tang20kCompact
) extends Accelerator(
  dataType = I8(),
  inputShape = Seq(8, 8, 4),
  modelSpec = Model.spec,
  axiConfig = axiConfig,
  engineConfig = engineConfig
)

object Model {
  val inputShape: Seq[Int] = Seq(8, 8, 4)

  val spec: Seq[LayerSpec] = Seq(
    Conv2D(inChannels = 4, outChannels = 16, kernelSize = 3), // L0 -> node 1 (6x6x16)
    ReLU(),                                                    // L1 -> node 2 (fused)
    MaxPool2D(poolSize = 2, stride = 2),                       // L2 -> node 3 (3x3x16)
    Flatten(),                                                 // L3 -> node 4 (144)
    Linear(inFeatures = 144, outFeatures = 256),               // L4 -> node 5 (256)
    ReLU(),                                                    // L5 -> node 6 (fused, residual A)
    Linear(inFeatures = 256, outFeatures = 256),               // L6 -> node 7 (256)
    ReLU(),                                                    // L7 -> node 8 (fused)
    Linear(inFeatures = 256, outFeatures = 256),               // L8 -> node 9 (256, residual B)
    Add(6, 9),                                                 // L9 -> node 10 (residual Add)
    Linear(inFeatures = 256, outFeatures = 256),               // L10 -> node 11 (256)
    ReLU(),                                                    // L11 -> node 12 (fused)
    Linear(inFeatures = 256, outFeatures = 16)                 // L12 -> node 13 (16)
  )
}
