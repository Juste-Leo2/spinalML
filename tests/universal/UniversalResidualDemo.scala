// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package tests.universal

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.nn._
import spinalML.dtypes._

/**
 * UniversalResidualDemo
 * Demonstrates skip connections in the Universal Bit-Exact Engine:
 * Conv2D -> ReLU -> Flatten -> Linear -> ReLU -> Linear -> Add(skip) -> Requantize.
 * The Add(3, 6) fuses the flat input (node 3, fan-out) with a 3-layer MLP
 * branch, i.e. a multi-operation residual connection: y = x + MLP(x).
 */
case class UniversalResidualDemo(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
) extends Accelerator(
  dataType = I8(),
  inputShape = UniversalResidualDemo.graph.inputShape,
  modelGraph = Some(UniversalResidualDemo.graph),
  axiConfig = axiConfig
)

object UniversalResidualDemo {
  val graph: DagGraph = DagGraph(Seq(6, 6, 1)) { x =>
    val flat = x
      .conv2d(outChannels = 2, kernelSize = 3, customType = Some(I16()))
      .relu()
      .flatten()
    val mlp = flat
      .linear(outFeatures = 8, customType = Some(I16()))
      .relu()
      .linear(outFeatures = 32, customType = Some(I16()))
    (flat + mlp).requantize(shift = 1, targetType = I8())
  }
}

