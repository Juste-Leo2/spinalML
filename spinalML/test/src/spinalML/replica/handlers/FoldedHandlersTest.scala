// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.replica.handlers

import org.scalatest.funsuite.AnyFunSuite
import spinal.core.{Component, SpinalConfig}
import spinalML.RoundingMode
import spinalML.dtypes.{BF16, I4, I8}
import spinalML.engine.{EngineConfig, FoldedLayerParams}
import spinalML.nn._
import spinalML.replica.HWArithmetic._
import spinalML.replica.{FloatTensor, FoldedReplica, IntTensor}

class FoldedHandlersTest extends AnyFunSuite {

  test("runtimeShiftRound matches PostQuant RNE tie-to-even and Truncate on +/- ties") {
    assert(FoldedHandlers.runtimeShiftRound(BigInt(3), 1, RoundingMode.Rne) == 2L)
    assert(FoldedHandlers.runtimeShiftRound(BigInt(1), 1, RoundingMode.Rne) == 0L)
    assert(FoldedHandlers.runtimeShiftRound(BigInt(-3), 1, RoundingMode.Rne) == -2L)
    assert(FoldedHandlers.runtimeShiftRound(BigInt(-1), 1, RoundingMode.Rne) == 0L)
    assert(FoldedHandlers.runtimeShiftRound(BigInt(-3), 1, RoundingMode.Truncate) == -2L)
    assert(FoldedHandlers.runtimeShiftRound(BigInt(3), 1, RoundingMode.Truncate) == 1L)
  }

  test("evalGemmConv2D applies PostQuant (bias + scaleMul + shift + clamp) and padding") {
    val cfg = EngineConfig.GemmFolded.tang20kCompact
    // 2x2x1 input, 2x2 kernel, padding=0 -> 1x1x1 output
    val in  = IntTensor(Seq(2, 2, 1), Seq(2L, -1L, 3L, 4L), 8)
    val c   = Conv2D(inChannels = 1, outChannels = 1, kernelSize = 2, customWeightType = Some(I4()))
    val p   = FoldedLayerParams(weightsInt = Seq(1, 2, -1, 3), biasesInt = Seq(5), scaleMuls = Seq(128), shift = 7, isW4 = true)
    // acc = 2*1 + (-1)*2 + 3*(-1) + 4*3 = 9; +5 = 14; *128 >> 7 = 14
    val (sh, out) = FoldedHandlers.evalGemmConv2D(c, in, Seq(2, 2, 1), p, cfg)
    assert(sh == Seq(1, 1, 1))
    assert(out.asInstanceOf[IntTensor].asInts == Seq(14L))

    // Symmetric padding=1 on 2x2x1 -> 3x3x1 output (top-left tap sees padded zeros outside border)
    val cPad = Conv2D(inChannels = 1, outChannels = 1, kernelSize = 2, customWeightType = Some(I4()),
      padTop = 1, padLeft = 1, padBottom = 1, padRight = 1)
    val (shPad, outPad) = FoldedHandlers.evalGemmConv2D(cPad, in, Seq(2, 2, 1), p, cfg)
    assert(shPad == Seq(3, 3, 1))
    // Top-left (yo=0, xo=0): only (ky=1, kx=1) hits (0,0)=2 -> 2*3 + 5 = 11
    assert(outPad.asInstanceOf[IntTensor].asInts.head == 11L)
  }

  test("evalPool2D distinguishes AvgPool RNE power-of-2 shift from MaxPool") {
    val in = IntTensor(Seq(2, 2, 1), Seq(1L, 2L, 3L, 4L), 8) // sum=10 -> 10 >> 2 = 2.5 -> RNE 2 (even)
    val (shAvg, avgOut) = FoldedHandlers.evalPool2D(in, Seq(2, 2, 1), poolSize = 2, stride = 2, isAvg = true, RoundingMode.Rne)
    val (shMax, maxOut) = FoldedHandlers.evalPool2D(in, Seq(2, 2, 1), poolSize = 2, stride = 2, isAvg = false, RoundingMode.Rne)
    assert(shAvg == Seq(1, 1, 1))
    assert(shMax == Seq(1, 1, 1))
    assert(avgOut.asInstanceOf[IntTensor].asInts == Seq(2L))
    assert(maxOut.asInstanceOf[IntTensor].asInts == Seq(4L))
  }

  test("evalAluAdd wraps mod 2^bitWidth and evalAluLeakyRelu shifts negatives") {
    val a = IntTensor(Seq(2), Seq(120L, -120L), 8)
    val b = IntTensor(Seq(2), Seq(20L, -20L), 8)
    val (_, sumOut) = FoldedHandlers.evalAluAdd(Seq(0, 1), Seq(2), Seq(a, b))
    // 140 -> -116, -140 -> 116 in signed 8-bit two's complement
    assert(sumOut.asInstanceOf[IntTensor].asInts == Seq(-116L, 116L))

    val lrIn = IntTensor(Seq(3), Seq(-8L, -3L, 5L), 8)
    val (_, lrOut) = FoldedHandlers.evalAluLeakyRelu(LeakyReLU(shift = 2), lrIn, Seq(3))
    assert(lrOut.asInstanceOf[IntTensor].asInts == Seq(-2L, -1L, 5L))
  }

  test("FoldedReplica builds deterministic params and traces MNIST W4A8 + BF16 DAG graphs") {
    SpinalConfig(targetDirectory = "out/tmp-folded-handlers-test").generateVerilog(new Component {
      val mnistSpec = Seq(
        Conv2D(inChannels = 1, outChannels = 2, kernelSize = 5, customWeightType = Some(I4())),
        ReLU(),
        MaxPool2D(poolSize = 2, stride = 2),
        Flatten(),
        Linear(inFeatures = 288, outFeatures = 10, customWeightType = Some(I4()))
      )
      val params = FoldedReplica.buildDeterministicParams(mnistSpec, Seq(28, 28, 1), isFloat = false)
      assert(params.keySet == Set(0, 4))
      assert(params(0).isW4 && params(0).weightsInt.length == 2 * 25)
      assert(params(4).isW4 && params(4).weightsInt.length == 10 * 288)

      val img    = IntTensor(Seq(28, 28, 1), Seq.tabulate(784)(i => ((i * 7 + 3) % 15 - 7).toLong), 8)
      val result = FoldedReplica.forwardWithTrace(mnistSpec, Seq(28, 28, 1), img, params, EngineConfig.GemmFolded.tang20kCompact)
      assert(result.traces.last.outShape == Seq(1, 10))
      assert(result.logits.length == 10)
      assert(result.logits.forall(v => v >= -128.0 && v <= 127.0))

      val dag = DagGraph(Seq(4, 8)) { x =>
        val a = x.linear(8)
        val b = a.relu()
        val c = a.linear(8)
        b + c
      }
      val bfParams = FoldedReplica.buildDeterministicParams(
        dag.layers, dag.inputShape, isFloat = true, expBits = 8, mantBits = 7, layerInputs = dag.layerInputs
      )
      val bfIn  = FloatTensor(dag.inputShape, Seq.tabulate(32)(i => fromDouble((i % 5 - 2) * 0.25, 8, 7)), 8, 7)
      val bfRes = FoldedReplica.forwardWithTrace(dag.layers, dag.inputShape, bfIn, bfParams, EngineConfig.GemmFolded.tang20kFast, dag.layerInputs)
      assert(bfRes.traces.last.outShape == Seq(4, 8))
      assert(bfRes.logits.length == 32)
    })
  }
}
