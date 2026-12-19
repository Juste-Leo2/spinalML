// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package tests.universal

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.nn._
import spinalML.attention.ClassicalAttention
import spinalML.dtypes._

/**
 * UniversalTransformerDemo
 * First full prefill transformer block in the universal bit-exact engine:
 *   Attention (2 heads, headDim 4) -> Add(x, Attn(x))    [residual #1]
 *   -> Linear(8->16) -> ReLU -> Linear(16->8) -> Add     [residual #2]
 * Built with the functional DagGraph API. FP8.
 */
case class UniversalTransformerDemo(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
) extends Accelerator(
  dataType = FP8_E4M3(),
  inputShape = UniversalTransformerDemo.graph.inputShape,
  modelGraph = Some(UniversalTransformerDemo.graph),
  axiConfig = axiConfig
)

object UniversalTransformerDemo {
  val graph: DagGraph = DagGraph(Seq(4, 8)) { x =>
    val attn = x.apply(ClassicalAttention(
      embedDim = 8, numHeads = 2,
      customType = Some(FP8_E4M3()),
      customWeightType = Some(FP8_E4M3())
    ))
    val h = x + attn
    val mlp = h
      .linear(outFeatures = 16, customType = Some(FP8_E4M3()), customWeightType = Some(FP8_E4M3()))
      .relu()
      .linear(outFeatures = 8, customType = Some(FP8_E4M3()), customWeightType = Some(FP8_E4M3()))
    h + mlp
  }
}

