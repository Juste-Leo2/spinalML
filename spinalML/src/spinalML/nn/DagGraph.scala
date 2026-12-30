// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import spinal.core.{Data, HardType}
import spinalML.RoundingMode

/**
 * Single computation node in a [[DagGraph]].
 *
 * Node `0` is implicitly the network input tensor. Each [[DagNode]] has
 * `id == index + 1` and strictly backward `inputs` (`0 <= inp < id`),
 * guaranteeing topological order and acyclicity by construction.
 */
case class DagNode(
  id: Int,
  spec: LayerSpec,
  inputs: Seq[Int]
) {
  require(id >= 1, s"DagNode id must be >= 1 (got $id; node 0 is reserved for the network input)")
  require(inputs.nonEmpty, s"DagNode $id (${spec.getClass.getSimpleName}) must have at least one input")
  for (inp <- inputs) {
    require(inp >= 0 && inp < id,
      s"DagNode $id (${spec.getClass.getSimpleName}) references invalid/forward node $inp (valid: [0..${id - 1}])")
  }
  spec match {
    case _: Add | _: Concat =>
      require(inputs.length == 2, s"${spec.getClass.getSimpleName} requires exactly 2 inputs (got ${inputs.length})")
      require(inputs(0) != inputs(1), s"${spec.getClass.getSimpleName} requires two distinct input nodes (got ${inputs(0)})")
    case _ =>
      require(inputs.length == 1, s"${spec.getClass.getSimpleName} requires exactly 1 input (got ${inputs.length})")
  }
}

/**
 * Immutable DAG intermediate representation consumed by both `Sequential` (Dataflow)
 * and `FoldedPlanner` (GemmFolded).
 */
case class DagGraph(
  inputShape: Seq[Int],
  nodes: Seq[DagNode]
) {
  val nodeShapes: Seq[Seq[Int]] = {
    val shapes = scala.collection.mutable.ArrayBuffer[Seq[Int]](inputShape)
    for ((node, i) <- nodes.zipWithIndex) {
      require(node.id == i + 1, s"DagGraph nodes must be numbered sequentially from 1 (expected ${i + 1}, got ${node.id})")
      val outShape = node.spec match {
        case _: Add =>
          val sa = shapes(node.inputs(0))
          val sb = shapes(node.inputs(1))
          require(sa == sb, s"Add(${node.inputs(0)}, ${node.inputs(1)}) requires identical shapes: $sa vs $sb")
          sa
        case cc: Concat =>
          val sa = shapes(node.inputs(0))
          val sb = shapes(node.inputs(1))
          require(sa.length == sb.length, s"Concat rank mismatch: $sa vs $sb")
          val effAxis = if (cc.axis < 0) sa.length + cc.axis else cc.axis
          if (effAxis == 0) {
            require(sa.tail == sb.tail,
              s"Concat(${node.inputs(0)}, ${node.inputs(1)}, axis=0) requires identical tail shapes: $sa vs $sb")
            sa.updated(0, sa.head + sb.head)
          } else if (effAxis == sa.length - 1) {
            require(sa.dropRight(1) == sb.dropRight(1),
              s"Concat(${node.inputs(0)}, ${node.inputs(1)}, axis=$effAxis) requires identical leading shapes: $sa vs $sb")
            sa.dropRight(1) :+ (sa.last + sb.last)
          } else {
            throw new IllegalArgumentException(
              s"Concat supports axis 0 or last/channel axis (${sa.length - 1} / -1), got axis=${cc.axis}")
          }
        case other =>
          other.getOutShape(shapes(node.inputs.head))
      }
      shapes += outShape
    }
    shapes.toSeq
  }

  /** Ordered layer specs (`node i` output corresponds to node id `i + 1`). */
  def layers: Seq[LayerSpec] = nodes.map(_.spec)

  /** Explicit input node IDs per layer index (`layerInputs(i)` feeds `layers(i)`). */
  def layerInputs: Seq[Seq[Int]] = nodes.map(_.inputs)

  /** Shape of the final output node. */
  def outputShape: Seq[Int] = nodeShapes.last

  /** Consumer layer indices per node id (`-1` marks the graph output). */
  def consumers: Seq[Seq[Int]] = {
    val nNodes = nodes.length + 1
    val cons   = Array.fill(nNodes)(scala.collection.mutable.ArrayBuffer[Int]())
    for ((node, i) <- nodes.zipWithIndex; inp <- node.inputs) {
      cons(inp) += i
    }
    cons(nNodes - 1) += -1
    cons.map(_.toSeq).toSeq
  }
}

/**
 * Typed handle to a tensor inside a [[DagBuilder]].
 *
 * Exposes a fluent Keras/PyTorch-style API without manual integer node indices.
 */
final class NodeRef private[nn] (
  private[nn] val builder: DagBuilder,
  val id: Int,
  val shape: Seq[Int]
) {
  /** Zero-based layer index in `DagGraph.layers` (undefined / `-1` for the network input node `0`). */
  def layerIdx: Int = id - 1

  def apply(spec: LayerSpec): NodeRef = builder.unary(spec, this)

  def conv2d(
    outChannels: Int,
    kernelSize: Int,
    customType: Option[HardType[Data]] = None,
    customWeightType: Option[HardType[Data]] = None,
    weightLanes: Int = -1,
    lanes: Int = 1,
    spillKSlice: Int = -1,
    hasBias: Boolean = true,
    padding: Int = 0,
    pads: Option[(Int, Int, Int, Int)] = None, // (top, left, bottom, right)
    stride: Int = 1
  ): NodeRef = {
    val (pTop, pLeft, pBottom, pRight) = pads.getOrElse((padding, padding, padding, padding))
    apply(Conv2D(
      inChannels = shape.last,
      outChannels = outChannels,
      kernelSize = kernelSize,
      customType = customType,
      customWeightType = customWeightType,
      weightLanes = weightLanes,
      lanes = lanes,
      spillKSlice = spillKSlice,
      hasBias = hasBias,
      padTop = pTop,
      padLeft = pLeft,
      padBottom = pBottom,
      padRight = pRight,
      stride = stride
    ))
  }

  def conv1d(
    outChannels: Int,
    kernelSize: Int,
    customType: Option[HardType[Data]] = None,
    customWeightType: Option[HardType[Data]] = None,
    weightLanes: Int = -1,
    lanes: Int = 1,
    spillKSlice: Int = -1,
    hasBias: Boolean = true,
    stride: Int = 1
  ): NodeRef = apply(Conv1D(
    inChannels = shape.last,
    outChannels = outChannels,
    kernelSize = kernelSize,
    customType = customType,
    customWeightType = customWeightType,
    weightLanes = weightLanes,
    lanes = lanes,
    spillKSlice = spillKSlice,
    hasBias = hasBias,
    stride = stride
  ))

  def linear(
    outFeatures: Int,
    customType: Option[HardType[Data]] = None,
    customWeightType: Option[HardType[Data]] = None,
    weightScales: Seq[Double] = Seq(1.0),
    weightLanes: Int = -1,
    lanes: Int = 1,
    spillKSlice: Int = -1,
    hasBias: Boolean = true
  ): NodeRef = apply(Linear(
    inFeatures = shape.last,
    outFeatures = outFeatures,
    customType = customType,
    customWeightType = customWeightType,
    weightScales = weightScales,
    weightLanes = weightLanes,
    lanes = lanes,
    spillKSlice = spillKSlice,
    hasBias = hasBias
  ))

  def relu(): NodeRef = apply(ReLU())

  def leakyReLU(shift: Int = 2): NodeRef = apply(LeakyReLU(shift = shift))

  def sigmoid(
    inputScale: Double = 1.0,
    inputZeroPoint: Int = 0,
    rounding: Option[RoundingMode] = None
  ): NodeRef = apply(Sigmoid(inputScale = inputScale, inputZeroPoint = inputZeroPoint, rounding = rounding))

  def tanh(
    inputScale: Double = 1.0,
    inputZeroPoint: Int = 0,
    rounding: Option[RoundingMode] = None
  ): NodeRef = apply(Tanh(inputScale = inputScale, inputZeroPoint = inputZeroPoint, rounding = rounding))

  def softmax(lanes: Int = 1): NodeRef = apply(Softmax(lanes = lanes))

  def batchNorm1d(
    lanes: Int = -1,
    shift: Int = 0,
    rounding: Option[RoundingMode] = None
  ): NodeRef = apply(BatchNorm1D(features = shape.last, lanes = lanes, shift = shift, rounding = rounding))

  def layerNorm1d(lanes: Int = -1): NodeRef = apply(LayerNorm1D(features = shape.last, lanes = lanes))

  def maxPool1d(poolSize: Int, stride: Int, lanes: Int = -1): NodeRef =
    apply(MaxPool1D(poolSize = poolSize, stride = stride, lanes = lanes))

  def avgPool1d(poolSize: Int, stride: Int, lanes: Int = -1, rounding: Option[RoundingMode] = None): NodeRef =
    apply(AvgPool1D(poolSize = poolSize, stride = stride, lanes = lanes, rounding = rounding))

  def maxPool2d(poolSize: Int, stride: Int, lanes: Int = 1): NodeRef =
    apply(MaxPool2D(poolSize = poolSize, stride = stride, lanes = lanes))

  def avgPool2d(poolSize: Int, stride: Int, lanes: Int = 1, rounding: Option[RoundingMode] = None): NodeRef =
    apply(AvgPool2D(poolSize = poolSize, stride = stride, lanes = lanes, rounding = rounding))

  def cast(
    targetType: HardType[Data],
    scales: Seq[Double] = Seq(1.0),
    runtimeScale: Boolean = false,
    rounding: Option[RoundingMode] = None
  ): NodeRef = apply(Cast(targetType = targetType, scales = scales, runtimeScale = runtimeScale, rounding = rounding))

  def flatten(): NodeRef = apply(Flatten())

  def requantize(shift: Int, targetType: HardType[Data], rounding: Option[RoundingMode] = None): NodeRef =
    apply(Requantize(shift = shift, targetType = targetType, rounding = rounding))

  def repack(newLanes: Int): NodeRef = apply(Repack(newLanes = newLanes))

  def +(other: NodeRef): NodeRef = builder.add(this, other)

  def add(other: NodeRef): NodeRef = builder.add(this, other)

  def concat(other: NodeRef, axis: Int = 0, lanes: Int = 1): NodeRef =
    builder.concat(this, other, axis = axis, lanes = lanes)
}

/** Mutable graph builder backing [[DagGraph.apply]]. */
final class DagBuilder(val inputShape: Seq[Int]) {
  private val nodesBuf = scala.collection.mutable.ArrayBuffer[DagNode]()

  val input: NodeRef = new NodeRef(this, id = 0, shape = inputShape)

  private def checkOwner(ref: NodeRef): Unit =
    require(ref.builder eq this, s"NodeRef ${ref.id} belongs to a different DagBuilder")

  def unary(spec: LayerSpec, x: NodeRef): NodeRef = {
    checkOwner(x)
    val id       = nodesBuf.length + 1
    val outShape = spec.getOutShape(x.shape)
    nodesBuf += DagNode(id = id, spec = spec, inputs = Seq(x.id))
    new NodeRef(this, id = id, shape = outShape)
  }

  def add(a: NodeRef, b: NodeRef): NodeRef = {
    checkOwner(a); checkOwner(b)
    require(a.id != b.id, s"Add requires two distinct nodes (got node ${a.id})")
    require(a.shape == b.shape, s"Add shape mismatch: ${a.shape} vs ${b.shape}")
    val id = nodesBuf.length + 1
    nodesBuf += DagNode(id = id, spec = Add(), inputs = Seq(a.id, b.id))
    new NodeRef(this, id = id, shape = a.shape)
  }

  def concat(a: NodeRef, b: NodeRef, axis: Int = 0, lanes: Int = 1): NodeRef = {
    checkOwner(a); checkOwner(b)
    require(a.id != b.id, s"Concat requires two distinct nodes (got node ${a.id})")
    require(a.shape.length == b.shape.length, s"Concat rank mismatch: ${a.shape} vs ${b.shape}")
    val effAxis = if (axis < 0) a.shape.length + axis else axis
    val outShape = if (effAxis == 0) {
      require(a.shape.tail == b.shape.tail,
        s"Concat(axis=0) tail shape mismatch: ${a.shape} vs ${b.shape}")
      a.shape.updated(0, a.shape.head + b.shape.head)
    } else if (effAxis == a.shape.length - 1) {
      require(a.shape.dropRight(1) == b.shape.dropRight(1),
        s"Concat(axis=$effAxis) leading shape mismatch: ${a.shape} vs ${b.shape}")
      a.shape.dropRight(1) :+ (a.shape.last + b.shape.last)
    } else {
      throw new IllegalArgumentException(
        s"Concat supports axis 0 or last/channel axis (${a.shape.length - 1} / -1), got axis=$axis")
    }
    val id = nodesBuf.length + 1
    nodesBuf += DagNode(id = id, spec = Concat(axis = effAxis, lanes = lanes), inputs = Seq(a.id, b.id))
    new NodeRef(this, id = id, shape = outShape)
  }

  def build(output: NodeRef): DagGraph = {
    checkOwner(output)
    require(nodesBuf.nonEmpty, "DagGraph must contain at least one layer")
    require(output.id == nodesBuf.length,
      s"DagGraph output must be the last created node (${nodesBuf.length}), got node ${output.id}")
    DagGraph(inputShape = inputShape, nodes = nodesBuf.toSeq)
  }
}

object DagGraph {
  /** Functional builder: `DagGraph(Seq(8, 8, 4)) { x => ... }`. */
  def apply(inputShape: Seq[Int])(f: NodeRef => NodeRef): DagGraph = {
    val builder = new DagBuilder(inputShape)
    val out     = f(builder.input)
    builder.build(out)
  }

  /** Lift a purely sequential `Seq[LayerSpec]` into a linear [[DagGraph]]. */
  def fromSequential(inputShape: Seq[Int], layers: Seq[LayerSpec]): DagGraph = {
    val nodes = layers.zipWithIndex.map { case (spec, i) =>
      spec match {
        case _: Add | _: Concat =>
          throw new IllegalArgumentException(
            s"${spec.getClass.getSimpleName} requires explicit graph edges: build the model with DagGraph(...) instead of a flat Seq[LayerSpec]")
        case _ =>
          DagNode(id = i + 1, spec = spec, inputs = Seq(i))
      }
    }
    DagGraph(inputShape = inputShape, nodes = nodes)
  }
}
