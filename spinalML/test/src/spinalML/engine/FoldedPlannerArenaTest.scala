// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinalML.dtypes.{I4, I8}
import spinalML.nn._

class FoldedPlannerArenaTest extends AnyFunSuite {

  private def compactCfg(budgetBytes: Int): EngineConfig = EngineConfig(
    mode = EngineMode.GemmFolded,
    macN = 4,
    macK = 4,
    vecLanes = 1,
    tileMax = (32, 32, 64),
    onChipSramBudgetBytes = budgetBytes,
    spatialTiling = false
  )

  private def assertNoIntraLayerOverlap(plan: FoldedPlan): Unit = {
    for (p <- plan.passes) p match {
      case g: GemmPassDesc =>
        val inWords  = g.hIn * g.wordsPerRow
        val outWords = g.mTot * g.dstRowStrideWords
        val inEnd    = g.aBaseWord + inWords
        val outEnd   = g.dstBaseWord + outWords
        val disjoint = outEnd <= g.aBaseWord || inEnd <= g.dstBaseWord
        assert(disjoint, s"GEMM input [${g.aBaseWord}..$inEnd) overlaps output [${g.dstBaseWord}..$outEnd) on layer ${g.srcLayerIdx}")
        assert(g.aBaseWord >= 0 && inEnd <= plan.hwProfile.sramAWords, s"GEMM input out of SRAM_A bounds on layer ${g.srcLayerIdx}")
        assert(g.dstBaseWord >= 0 && outEnd <= plan.hwProfile.sramAWords, s"GEMM output out of SRAM_A bounds on layer ${g.srcLayerIdx}")
      case _ =>
    }
  }

  test("SramArena ping-pong avoids fragmentation for 1024 -> 4096 -> 4096 chain in 8192 words") {
    val modelSpec: Seq[LayerSpec] = Seq(
      Conv2D(inChannels = 4, outChannels = 16, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      Conv2D(inChannels = 16, outChannels = 16, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU(),
      Conv2D(inChannels = 16, outChannels = 16, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I4())),
      ReLU()
    )
    val plan = FoldedPlanner.plan(
      dataType = I8(),
      inputShape = Seq(32, 32, 4), // 1024 words
      modelSpec = modelSpec,
      paramsByLayer = Map.empty,
      engineCfg = compactCfg(budgetBytes = 32768),
      axiDataWidth = 128
    )

    assert(plan.hwProfile.sramAWords == 8192)
    assert(plan.totalSpillBytes == 0, s"Expected zero spill with ping-pong allocation, got passes: ${plan.passes}")
    assertNoIntraLayerOverlap(plan)

    val gemms = plan.passes.collect { case g: GemmPassDesc => g }
    assert(gemms.length == 3)
    assert(gemms(0).aBaseWord == 0)
    assert(gemms(0).dstBaseWord == 4096)
    assert(gemms(1).aBaseWord == 4096)
    assert(gemms(1).dstBaseWord == 0)
    assert(gemms(2).aBaseWord == 0)
    assert(gemms(2).dstBaseWord == 4096)
  }

  test("SramArena ping-pong handles 64x64 RPS-like CNN (1->4->16->16) inside 8192 words without spill") {
    val modelSpec: Seq[LayerSpec] = Seq(
      Conv2D(inChannels = 1, outChannels = 4, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2), // 32x32x4 = 1024w
      Conv2D(inChannels = 4, outChannels = 16, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      Conv2D(inChannels = 16, outChannels = 16, kernelSize = 3, padTop = 1, padLeft = 1, padBottom = 1, padRight = 1, customWeightType = Some(I8())),
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2), // 16x16x16 = 1024w
      Flatten(),
      Linear(inFeatures = 4096, outFeatures = 8, customWeightType = Some(I8()))
    )
    val plan = FoldedPlanner.plan(
      dataType = I8(),
      inputShape = Seq(64, 64, 1), // 4096 words
      modelSpec = modelSpec,
      paramsByLayer = Map.empty,
      engineCfg = compactCfg(budgetBytes = 32768),
      axiDataWidth = 128
    )

    assert(plan.hwProfile.sramAWords == 8192)
    assert(plan.totalSpillBytes == 0, s"Expected zero spill for RPS-like chain, got passes: ${plan.passes}")
    assertNoIntraLayerOverlap(plan)
  }
}
