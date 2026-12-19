// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package tests.universal

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.nn._
import spinalML.dtypes._

/**
 * UniversalPoolNormDemo
 * Covers the last ops absent from the universal demos:
 * Conv1D -> MaxPool1D -> Cast(int->FP8) -> BatchNorm1D -> LayerNorm1D
 *   -> Flatten -> 2x Linear (fan-out) -> Concat(axis 0) -> [2, 2] FP8.
 */
case class UniversalPoolNormDemo(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
) extends Accelerator(
  dataType = I8(),
  inputShape = UniversalPoolNormDemo.graph.inputShape,
  modelGraph = Some(UniversalPoolNormDemo.graph),
  axiConfig = axiConfig
)

object UniversalPoolNormDemo {
  val graph: DagGraph = DagGraph(Seq(8, 2)) { x =>
    val flat = x
      .conv1d(outChannels = 2, kernelSize = 3, customType = Some(I16()))
      .maxPool1d(poolSize = 2, stride = 2)
      .cast(targetType = FP8_E4M3())
      .batchNorm1d()
      .layerNorm1d()
      .flatten()
    val a = flat.linear(outFeatures = 2, customType = Some(FP8_E4M3()), customWeightType = Some(FP8_E4M3()))
    val b = a.linear(outFeatures = 2, customType = Some(FP8_E4M3()), customWeightType = Some(FP8_E4M3()))
    a.concat(b)
  }
}

