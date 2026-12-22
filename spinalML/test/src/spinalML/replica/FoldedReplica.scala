// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.replica

import scala.collection.mutable.ArrayBuffer
import scala.util.Random
import spinal.core.{Data, HardType, SInt, UInt, log2Up}
import spinalML.dtypes.FloatML
import spinalML.engine.{EngineConfig, FoldedLayerParams}
import spinalML.nn._
import spinalML.replica.HWArithmetic._
import spinalML.replica.handlers._

/**
 * Universal bit-exact software replica and deterministic parameter generator
 * for `EngineMode.GemmFolded` accelerators.
 */
object FoldedReplica {

  private def signExtend4(v: Int): Int = {
    val n = v & 0xF
    if ((n & 0x8) != 0) n - 16 else n
  }

  private def inferNodeShapes(
    inputShape: Seq[Int],
    layers: Seq[LayerSpec],
    effInputs: Seq[Seq[Int]]
  ): Seq[Seq[Int]] = {
    val shapes = ArrayBuffer[Seq[Int]](inputShape)
    for ((spec, idx) <- layers.zipWithIndex) {
      val inNodes = effInputs(idx)
      val outShape = spec match {
        case cc: Concat =>
          val sa = shapes(inNodes(0))
          val sb = shapes(inNodes(1))
          val effAxis = if (cc.axis < 0) sa.length + cc.axis else cc.axis
          if (effAxis == 0) sa.updated(0, sa.head + sb.head)
          else sa.dropRight(1) :+ (sa.last + sb.last)
        case _ =>
          spec.getOutShape(shapes(inNodes.head))
      }
      shapes += outShape
    }
    shapes.toSeq
  }

  private def buildGemmLayerParams(
    outC: Int,
    kElems: Int,
    isW4: Boolean,
    hasBias: Boolean,
    isFloat: Boolean,
    expBits: Int,
    mantBits: Int,
    rng: Random
  ): FoldedLayerParams = {
    if (isFloat) {
      val wDouble = Seq.fill(outC * kElems) {
        val raw = (rng.nextInt(11) - 5) * 0.125
        decode(fromDouble(raw, expBits, mantBits), expBits, mantBits)
      }
      val bDouble = if (hasBias) Seq.fill(outC)(decode(fromDouble((rng.nextInt(5) - 2) * 0.125, expBits, mantBits), expBits, mantBits)) else Seq.empty
      FoldedLayerParams(weightsDouble = wDouble, biasesDouble = bDouble, scaleDoubles = Seq(1.0), isW4 = isW4)
    } else {
      val wInt =
        if (isW4) Seq.fill(outC * kElems)(signExtend4(rng.nextInt(16)))
        else Seq.fill(outC * kElems)(rng.nextInt(11) - 5)
      val bInt  = if (hasBias) Seq.fill(outC)(rng.nextInt(17) - 8) else Seq.empty
      val shift = (log2Up(kElems max 2) + 6) min 12
      val muls  = Seq.fill(outC)(128 + rng.nextInt(96))
      FoldedLayerParams(weightsInt = wInt, biasesInt = bInt, scaleMuls = muls, shift = shift, isW4 = isW4)
    }
  }

  /**
   * Generates deterministic `FoldedLayerParams` for every parameterized layer in `layers`,
   * preserving any explicit overrides already provided in `existing`.
   */
  def buildDeterministicParams[T <: Data](
    layers: Seq[LayerSpec],
    dataType: HardType[T],
    inputShape: Seq[Int],
    layerInputs: Seq[Seq[Int]],
    existing: Map[Int, FoldedLayerParams],
    seed: Long
  ): Map[Int, FoldedLayerParams] = {
    val dt      = dataType()
    val isFloat = dt.isInstanceOf[FloatML]
    val (expBits, mantBits) = if (isFloat) { val f = dt.asInstanceOf[FloatML]; (f.expBits, f.mantBits) } else (0, 0)
    buildDeterministicParams(layers, inputShape, isFloat, expBits, mantBits, layerInputs, existing, seed)
  }

  def buildDeterministicParams(
    layers: Seq[LayerSpec],
    inputShape: Seq[Int],
    isFloat: Boolean = false,
    expBits: Int = 0,
    mantBits: Int = 0,
    layerInputs: Seq[Seq[Int]] = Nil,
    existing: Map[Int, FoldedLayerParams] = Map.empty,
    seed: Long = 0x5EED42L
  ): Map[Int, FoldedLayerParams] = {
    val effInputs  = if (layerInputs.nonEmpty) layerInputs else DagGraph.fromSequential(inputShape, layers).layerInputs
    val nodeShapes = inferNodeShapes(inputShape, layers, effInputs)
    val rng        = new Random(seed)
    val out        = scala.collection.mutable.Map[Int, FoldedLayerParams]() ++ existing

    for ((spec, idx) <- layers.zipWithIndex if !out.contains(idx)) {
      val inShape = nodeShapes(effInputs(idx).head)
      spec match {
        case c: Conv2D =>
          val isW4   = c.customWeightType.exists(_.getBitsWidth == 4)
          val kElems = c.kernelSize * c.kernelSize * c.inChannels
          out(idx) = buildGemmLayerParams(c.outChannels, kElems, isW4, c.hasBias, isFloat, expBits, mantBits, rng)
        case c: Conv1D =>
          val isW4   = c.customWeightType.exists(_.getBitsWidth == 4)
          val kElems = c.kernelSize * c.inChannels
          out(idx) = buildGemmLayerParams(c.outChannels, kElems, isW4, c.hasBias, isFloat, expBits, mantBits, rng)
        case l: Linear =>
          val isW4   = l.customWeightType.exists(_.getBitsWidth == 4)
          val inF    = if (l.inFeatures > 0) l.inFeatures else inShape.last
          out(idx) = buildGemmLayerParams(l.outFeatures, inF, isW4, l.hasBias, isFloat, expBits, mantBits, rng)
        case ln: LayerNorm1D =>
          out(idx) = FoldedLayerParams(
            gammaDouble = Seq.fill(ln.features)(1.0),
            betaDouble = Seq.fill(ln.features)(0.0),
            gammaInt = Seq.fill(ln.features)(1),
            betaInt = Seq.fill(ln.features)(0)
          )
        case _ =>
      }
    }
    out.toMap
  }

  private def evalLayer(
    spec: LayerSpec,
    inNodes: Seq[Int],
    inTensor: ReplicaTensor,
    inShape: Seq[Int],
    p: FoldedLayerParams,
    engineCfg: EngineConfig,
    nodeOutputs: Seq[ReplicaTensor]
  ): (Seq[Int], ReplicaTensor) = spec match {
    case c: Conv2D       => FoldedHandlers.evalGemmConv2D(c, inTensor, inShape, p, engineCfg)
    case c: Conv1D       => FoldedHandlers.evalGemmConv1D(c, inTensor, inShape, p, engineCfg)
    case l: Linear       => FoldedHandlers.evalGemmLinear(l, inTensor, inShape, p, engineCfg)
    case mp: MaxPool2D   => FoldedHandlers.evalPool2D(inTensor, inShape, mp.poolSize, mp.stride, isAvg = false, engineCfg.rounding)
    case ap: AvgPool2D   => FoldedHandlers.evalPool2D(inTensor, inShape, ap.poolSize, ap.stride, isAvg = true, engineCfg.rounding)
    case mp: MaxPool1D   => FoldedHandlers.evalPool1D(inTensor, inShape, mp.poolSize, mp.stride, isAvg = false, engineCfg.rounding)
    case ap: AvgPool1D   => FoldedHandlers.evalPool1D(inTensor, inShape, ap.poolSize, ap.stride, isAvg = true, engineCfg.rounding)
    case _: Flatten      => TransformHandlers.evalFlatten(inTensor, inShape)
    case _: Add          => FoldedHandlers.evalAluAdd(inNodes, inShape, nodeOutputs)
    case cc: Concat      => DagHandlers.evalConcat(cc, inNodes, inShape, nodeOutputs)
    case _: ReLU         => ActivationHandlers.evalReLU(inTensor, inShape)
    case lr: LeakyReLU   => FoldedHandlers.evalAluLeakyRelu(lr, inTensor, inShape)
    case sm: Sigmoid     => ActivationHandlers.evalSigmoid(sm, inTensor, inShape)
    case th: Tanh        => ActivationHandlers.evalTanh(th, inTensor, inShape)
    case _: Softmax      => ActivationHandlers.evalSoftmax(inTensor, inShape)
    case ln: LayerNorm1D => FoldedHandlers.evalLayerNorm(ln, inTensor, inShape, p)
    case other =>
      throw new IllegalArgumentException(s"FoldedReplica: unsupported LayerSpec ${other.getClass.getSimpleName}")
  }

  private def formatPreview(s: Seq[Double]): String =
    s.map(v => f"$v%6.3f").mkString("[", ", ", "]")

  def forwardWithTrace(
    layers: Seq[LayerSpec],
    inputShape: Seq[Int],
    inputTensor: ReplicaTensor,
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    layerInputs: Seq[Seq[Int]] = Nil
  ): ForwardResult = {
    println("\n" + "=" * 80)
    println("GemmFolded Architecture & Intermediate Activation Trace:")
    println("-" * 80)
    val inDoubles = inputTensor.toDoubles
    val inMin     = if (inDoubles.nonEmpty) inDoubles.min else 0.0
    val inMax     = if (inDoubles.nonEmpty) inDoubles.max else 0.0
    println(f"Input Tensor        : shape ${inputShape.mkString("x")}%-12s | first3=${formatPreview(inDoubles.take(3))} ... last3=${formatPreview(inDoubles.takeRight(3))} | min=$inMin%6.3f, max=$inMax%6.3f")

    val effInputs   = if (layerInputs.nonEmpty) layerInputs else DagGraph.fromSequential(inputShape, layers).layerInputs
    val nodeOutputs = ArrayBuffer[ReplicaTensor](inputTensor)
    val nodeShapes  = ArrayBuffer[Seq[Int]](inputShape)
    val traces      = ArrayBuffer[LayerExecutionTrace]()

    for (i <- layers.indices) {
      val layer    = layers(i)
      val inNodes  = effInputs(i)
      val inTensor = nodeOutputs(inNodes.head)
      val inShape  = nodeShapes(inNodes.head)
      val p        = paramsByLayer.getOrElse(i, FoldedLayerParams())

      val (nextShape, nextTensor) = evalLayer(layer, inNodes, inTensor, inShape, p, engineCfg, nodeOutputs)
      val doubles = nextTensor.toDoubles
      val minVal  = if (doubles.nonEmpty) doubles.min else 0.0
      val maxVal  = if (doubles.nonEmpty) doubles.max else 0.0
      println(f"Layer $i%2d (${layer.getClass.getSimpleName}%-10s): shape ${nextShape.mkString("x")}%-12s | first3=${formatPreview(doubles.take(3))} ... last3=${formatPreview(doubles.takeRight(3))} | min=$minVal%6.3f, max=$maxVal%6.3f")

      val floats = nextTensor match {
        case ft: FloatTensor => ft.asFloats
        case _               => Nil
      }
      traces += LayerExecutionTrace(
        layerIdx = i,
        layerName = layer.getClass.getSimpleName,
        outShape = nextShape,
        first3 = doubles.take(3),
        last3 = doubles.takeRight(3),
        minVal = minVal,
        maxVal = maxVal,
        tensor = floats,
        replicaTensor = Some(nextTensor)
      )
      nodeOutputs += nextTensor
      nodeShapes += nextShape
    }

    println("=" * 80 + "\n")
    ForwardResult(nodeOutputs.last.toDoubles, traces.toSeq)
  }
}
