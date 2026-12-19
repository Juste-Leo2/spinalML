// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.replica.handlers

import spinalML.nn.{Add, Concat}
import spinalML.replica.{FloatTensor, IntTensor, LayerReplicas, ReplicaTensor}

object DagHandlers {

  /** Dispatch to LayerReplicas for DAG merges (Add, Concat) over explicit input node IDs. */
  def evalAdd(
    inputs: Seq[Int],
    curShape: Seq[Int],
    nodeOutputs: Seq[ReplicaTensor]
  ): (Seq[Int], ReplicaTensor) = {
    require(inputs.length == 2, s"Add requires 2 inputs (got ${inputs.length})")
    val ta = nodeOutputs(inputs(0))
    val tb = nodeOutputs(inputs(1))
    val nextTensor: ReplicaTensor = (ta, tb) match {
      case (fa: FloatTensor, fb: FloatTensor) =>
        val out = LayerReplicas.add(fa.asFloats, fb.asFloats, fa.expBits, fa.mantBits)
        FloatTensor(curShape, out, fa.expBits, fa.mantBits)
      case (ia: IntTensor, ib: IntTensor) =>
        val out = ia.asInts.zip(ib.asInts).map { case (x, y) => x + y }
        IntTensor(curShape, out, ia.bitWidth)
      case _ =>
        throw new IllegalArgumentException("Cannot Add different tensor types")
    }
    (curShape, nextTensor)
  }

  private def interleaveLastAxis[T: scala.reflect.ClassTag](
    a: Seq[T],
    b: Seq[T],
    numRows: Int,
    chA: Int,
    chB: Int
  ): Seq[T] =
    (0 until numRows).flatMap { r =>
      a.slice(r * chA, (r + 1) * chA) ++ b.slice(r * chB, (r + 1) * chB)
    }

  def evalConcat(
    cc: Concat,
    inputs: Seq[Int],
    curShape: Seq[Int],
    nodeOutputs: Seq[ReplicaTensor]
  ): (Seq[Int], ReplicaTensor) = {
    require(inputs.length == 2, s"Concat requires 2 inputs (got ${inputs.length})")
    val ta = nodeOutputs(inputs(0))
    val tb = nodeOutputs(inputs(1))
    require(ta.shape.length == tb.shape.length, s"Concat rank mismatch: ${ta.shape} vs ${tb.shape}")
    val effAxis = if (cc.axis < 0) ta.shape.length + cc.axis else cc.axis
    require(effAxis == 0 || effAxis == ta.shape.length - 1,
      s"ModelReplica Concat supports axis 0 or last/channel axis (${ta.shape.length - 1} / -1), got axis=${cc.axis}")

    val (nShape, isChannelAxis): (Seq[Int], Boolean) =
      if (effAxis == 0) {
        require(ta.shape.tail == tb.shape.tail,
          s"Concat(axis=0) requires identical tail shapes: ${ta.shape} vs ${tb.shape}")
        (ta.shape.updated(0, ta.shape.head + tb.shape.head), false)
      } else {
        require(ta.shape.dropRight(1) == tb.shape.dropRight(1),
          s"Concat(axis=$effAxis) requires identical leading shapes: ${ta.shape} vs ${tb.shape}")
        (ta.shape.dropRight(1) :+ (ta.shape.last + tb.shape.last), true)
      }

    val numRows = if (ta.shape.length >= 2) ta.shape.dropRight(1).product else 1
    val chA = ta.shape.last
    val chB = tb.shape.last

    val nextTensor: ReplicaTensor = (ta, tb) match {
      case (fa: FloatTensor, fb: FloatTensor) =>
        val out =
          if (isChannelAxis) interleaveLastAxis(fa.asFloats, fb.asFloats, numRows, chA, chB)
          else LayerReplicas.concat(fa.asFloats, fb.asFloats)
        FloatTensor(nShape, out, fa.expBits, fa.mantBits)
      case (ia: IntTensor, ib: IntTensor) =>
        val out =
          if (isChannelAxis) interleaveLastAxis(ia.asInts, ib.asInts, numRows, chA, chB)
          else ia.asInts ++ ib.asInts
        IntTensor(nShape, out, ia.bitWidth)
      case _ =>
        throw new IllegalArgumentException("Cannot Concat different tensor types")
    }
    (nShape, nextTensor)
  }
}
