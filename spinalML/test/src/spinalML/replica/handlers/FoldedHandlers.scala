// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.replica.handlers

import spinal.core.log2Up
import spinalML.{RoundingConfig, RoundingMode}
import spinalML.engine.{EngineConfig, FoldedLayerParams}
import spinalML.nn._
import spinalML.replica.HWArithmetic._
import spinalML.replica.{FloatTensor, IntTensor, LayerReplicas, ReplicaTensor}

/**
 * Software handlers mirroring the `GemmFolded` RTL datapath (`GemmEngine` + `PostQuant` +
 * `ReducePoolUnit` + `VectorAluUnit` + `SharedSfuUnit`).
 */
object FoldedHandlers {

  /** Bit-exact mirror of `PostQuantMath.runtimeShiftRound`. */
  def runtimeShiftRound(value: BigInt, shift: Int, rounding: RoundingMode = RoundingConfig.current): Long = {
    if (shift <= 0) return value.toLong
    if (shift >= 64) return 0L
    if (rounding == RoundingMode.Truncate) {
      return (value >> shift).toLong
    }
    val rawShifted = value >> shift
    val guard      = value.testBit(shift - 1)
    val sticky     = shift >= 2 && (value & ((BigInt(1) << (shift - 1)) - 1)) != 0
    val roundUp    = guard && (sticky || rawShifted.testBit(0))
    (rawShifted + (if (roundUp) BigInt(1) else BigInt(0))).toLong
  }

  def clampSigned(value: Long, elemBits: Int): Long = {
    val minV = -(1L << (elemBits - 1))
    val maxV = (1L << (elemBits - 1)) - 1L
    math.max(minV, math.min(maxV, value))
  }

  def wrapSigned(value: Long, elemBits: Int): Long = {
    if (elemBits >= 64) return value
    val mask     = (1L << elemBits) - 1L
    val unsigned = value & mask
    val signBit  = 1L << (elemBits - 1)
    if ((unsigned & signBit) != 0) unsigned - (1L << elemBits) else unsigned
  }

  private def postQuantInt(
    acc: Long,
    oc: Int,
    hasBias: Boolean,
    p: FoldedLayerParams,
    outBits: Int,
    rounding: RoundingMode
  ): Long = {
    val bias     = if (hasBias && oc < p.biasesInt.length) p.biasesInt(oc).toLong else 0L
    val scaleMul =
      if (p.scaleMuls.length == 1) p.scaleMuls.head.toLong
      else if (oc < p.scaleMuls.length) p.scaleMuls(oc).toLong
      else 1L
    val prod   = BigInt(acc + bias) * BigInt(scaleMul)
    val scaled = runtimeShiftRound(prod, p.shift, rounding)
    clampSigned(scaled, outBits)
  }

  private def postQuantFloat(
    acc: F,
    oc: Int,
    hasBias: Boolean,
    p: FoldedLayerParams,
    expBits: Int,
    mantBits: Int
  ): F = {
    val bias =
      if (hasBias && oc < p.biasesDouble.length) fromDouble(p.biasesDouble(oc), expBits, mantBits)
      else PZERO
    val scale =
      if (p.scaleDoubles.length == 1) fromDouble(p.scaleDoubles.head, expBits, mantBits)
      else if (oc < p.scaleDoubles.length) fromDouble(p.scaleDoubles(oc), expBits, mantBits)
      else fromDouble(1.0, expBits, mantBits)
    fmul(fadd(acc, bias, expBits, mantBits), scale, expBits, mantBits)
  }

  private def macChunkTree(prods: Seq[F], macK: Int, expBits: Int, mantBits: Int): F = {
    var acc = PZERO
    for (chunk <- prods.grouped(macK)) {
      val padded = chunk.padTo(macK, PZERO)
      acc = fadd(acc, tree(padded, expBits, mantBits), expBits, mantBits)
    }
    acc
  }

  private def toGrid3DInt(it: IntTensor, h: Int, w: Int, inC: Int): Array[Array[Array[Long]]] = {
    val arr = Array.ofDim[Long](h, w, inC)
    val raw = it.asInts
    var idx = 0
    for (y <- 0 until h; x <- 0 until w; c <- 0 until inC) {
      arr(y)(x)(c) = if (idx < raw.length) raw(idx) else 0L
      idx += 1
    }
    arr
  }

  private def toGrid3DFloat(ft: FloatTensor, h: Int, w: Int, inC: Int): Array[Array[Array[F]]] = {
    val arr = Array.ofDim[F](h, w, inC)
    val raw = ft.asFloats
    var idx = 0
    for (y <- 0 until h; x <- 0 until w; c <- 0 until inC) {
      arr(y)(x)(c) = if (idx < raw.length) raw(idx) else PZERO
      idx += 1
    }
    arr
  }

  def evalGemmConv2D(
    c: Conv2D,
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    p: FoldedLayerParams,
    engineCfg: EngineConfig
  ): (Seq[Int], ReplicaTensor) = {
    val hIn   = curShape(0)
    val wIn   = curShape(1)
    val inC   = if (curShape.length >= 3) curShape(2) else 1
    val k     = c.kernelSize
    val outC  = c.outChannels
    val hOut  = (hIn + c.padTop + c.padBottom - k) / c.stride + 1
    val wOut  = (wIn + c.padLeft + c.padRight - k) / c.stride + 1
    val nextShape = Seq(hOut, wOut, outC)
    val tapStride = k * k * inC

    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val grid = toGrid3DInt(it, hIn, wIn, inC)
        val out = for (yo <- 0 until hOut; xo <- 0 until wOut; oc <- 0 until outC) yield {
          var acc = 0L
          for (ky <- 0 until k; kx <- 0 until k) {
            val iy = yo * c.stride - c.padTop + ky
            val ix = xo * c.stride - c.padLeft + kx
            if (iy >= 0 && iy < hIn && ix >= 0 && ix < wIn) {
              val wBase = oc * tapStride + (ky * k + kx) * inC
              for (ic <- 0 until inC) {
                acc += grid(iy)(ix)(ic) * p.weightsInt(wBase + ic).toLong
              }
            }
          }
          postQuantInt(acc, oc, c.hasBias, p, it.bitWidth, engineCfg.rounding)
        }
        IntTensor(nextShape, out, it.bitWidth)

      case ft: FloatTensor =>
        val grid = toGrid3DFloat(ft, hIn, wIn, inC)
        val out = for (yo <- 0 until hOut; xo <- 0 until wOut; oc <- 0 until outC) yield {
          var acc = PZERO
          for (ky <- 0 until k; kx <- 0 until k) {
            val iy = yo * c.stride - c.padTop + ky
            val ix = xo * c.stride - c.padLeft + kx
            val wBase = oc * tapStride + (ky * k + kx) * inC
            val tapProds = for (ic <- 0 until inC) yield {
              val pix = if (iy >= 0 && iy < hIn && ix >= 0 && ix < wIn) grid(iy)(ix)(ic) else PZERO
              val w   = fromDouble(p.weightsDouble(wBase + ic), ft.expBits, ft.mantBits)
              fmul(pix, w, ft.expBits, ft.mantBits)
            }
            acc = fadd(acc, macChunkTree(tapProds, engineCfg.macK, ft.expBits, ft.mantBits), ft.expBits, ft.mantBits)
          }
          postQuantFloat(acc, oc, c.hasBias, p, ft.expBits, ft.mantBits)
        }
        FloatTensor(nextShape, out, ft.expBits, ft.mantBits)
    }
    (nextShape, nextTensor)
  }

  def evalGemmConv1D(
    c: Conv1D,
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    p: FoldedLayerParams,
    engineCfg: EngineConfig
  ): (Seq[Int], ReplicaTensor) = {
    val lIn   = curShape(0)
    val inC   = if (curShape.length >= 2) curShape(1) else 1
    val k     = c.kernelSize
    val outC  = c.outChannels
    val lOut  = (lIn - k) / c.stride + 1
    val nextShape = Seq(lOut, outC)
    val tapStride = k * inC

    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val raw = it.asInts
        val out = for (pos <- 0 until lOut; oc <- 0 until outC) yield {
          var acc = 0L
          for (kk <- 0 until k; ic <- 0 until inC) {
            val pix = raw((pos * c.stride + kk) * inC + ic)
            val w   = p.weightsInt(oc * tapStride + kk * inC + ic).toLong
            acc += pix * w
          }
          postQuantInt(acc, oc, c.hasBias, p, it.bitWidth, engineCfg.rounding)
        }
        IntTensor(nextShape, out, it.bitWidth)

      case ft: FloatTensor =>
        val raw = ft.asFloats
        val out = for (pos <- 0 until lOut; oc <- 0 until outC) yield {
          var acc = PZERO
          for (kk <- 0 until k) {
            val tapProds = for (ic <- 0 until inC) yield {
              val pix = raw((pos * c.stride + kk) * inC + ic)
              val w   = fromDouble(p.weightsDouble(oc * tapStride + kk * inC + ic), ft.expBits, ft.mantBits)
              fmul(pix, w, ft.expBits, ft.mantBits)
            }
            acc = fadd(acc, macChunkTree(tapProds, engineCfg.macK, ft.expBits, ft.mantBits), ft.expBits, ft.mantBits)
          }
          postQuantFloat(acc, oc, c.hasBias, p, ft.expBits, ft.mantBits)
        }
        FloatTensor(nextShape, out, ft.expBits, ft.mantBits)
    }
    (nextShape, nextTensor)
  }

  def evalGemmLinear(
    l: Linear,
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    p: FoldedLayerParams,
    engineCfg: EngineConfig
  ): (Seq[Int], ReplicaTensor) = {
    val inF       = l.inFeatures
    val outF      = l.outFeatures
    val rows      = if (curShape.length >= 2) curShape.dropRight(1).product else 1
    val nextShape = if (curShape.length >= 2) curShape.dropRight(1) :+ outF else Seq(outF)

    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val raw = it.asInts
        val out = for (r <- 0 until rows; oc <- 0 until outF) yield {
          var acc = 0L
          val inBase = r * inF
          val wBase  = oc * inF
          for (k <- 0 until inF) {
            acc += raw(inBase + k) * p.weightsInt(wBase + k).toLong
          }
          postQuantInt(acc, oc, l.hasBias, p, it.bitWidth, engineCfg.rounding)
        }
        IntTensor(nextShape, out, it.bitWidth)

      case ft: FloatTensor =>
        val raw = ft.asFloats
        val out = for (r <- 0 until rows; oc <- 0 until outF) yield {
          val inBase = r * inF
          val wBase  = oc * inF
          val prods = for (k <- 0 until inF) yield {
            val w = fromDouble(p.weightsDouble(wBase + k), ft.expBits, ft.mantBits)
            fmul(raw(inBase + k), w, ft.expBits, ft.mantBits)
          }
          val acc = macChunkTree(prods, engineCfg.macK, ft.expBits, ft.mantBits)
          postQuantFloat(acc, oc, l.hasBias, p, ft.expBits, ft.mantBits)
        }
        FloatTensor(nextShape, out, ft.expBits, ft.mantBits)
    }
    (nextShape, nextTensor)
  }

  private def scaleFloatExp(v: F, shift: Int, expBits: Int, mantBits: Int): F = {
    if (v.e == 0 || v.e - shift <= 0) PZERO
    else F(v.s, v.e - shift, v.m)
  }

  private def widenToFp32(v: F, expBits: Int, mantBits: Int): F =
    fromDouble(decode(v, expBits, mantBits), 8, 23)

  private def roundFromFp32(v: F, expBits: Int, mantBits: Int): F =
    fromDouble(decode(v, 8, 23), expBits, mantBits)

  private def divAvgInt(sum: Long, divisor: Int, elemBits: Int, rounding: RoundingMode): Long = {
    if (spinal.core.isPow2(divisor)) {
      runtimeShiftRound(BigInt(sum), log2Up(divisor), rounding)
    } else {
      val maxAbs = (BigInt(1) << elemBits) * BigInt(divisor)
      val p = spinalML.ops.RequantizeMath.reciprocalParams(divisor, maxAbs, rounding)
      if (rounding == RoundingMode.Truncate && sum < 0) {
        -(((-BigInt(sum)) * p.mul) >> p.shift).toLong
      } else {
        runtimeShiftRound(BigInt(sum) * p.mul, p.shift, rounding)
      }
    }
  }

  private def divAvgFloat(sum: F, divisor: Int, expBits: Int, mantBits: Int): F = {
    if (spinal.core.isPow2(divisor)) scaleFloatExp(sum, log2Up(divisor), expBits, mantBits)
    else fmul(sum, fromDouble(1.0 / divisor.toDouble, expBits, mantBits), expBits, mantBits)
  }

  def evalPool2D(
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    poolSize: Int,
    stride: Int,
    isAvg: Boolean,
    rounding: RoundingMode
  ): (Seq[Int], ReplicaTensor) = {
    val hIn       = curShape(0)
    val wIn       = curShape(1)
    val c         = if (curShape.length >= 3) curShape(2) else 1
    val hOut      = (hIn - poolSize) / stride + 1
    val wOut      = (wIn - poolSize) / stride + 1
    val denom     = poolSize * poolSize
    val nextShape = Seq(hOut, wOut, c)

    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val grid = toGrid3DInt(it, hIn, wIn, c)
        val out = for (yo <- 0 until hOut; xo <- 0 until wOut; ch <- 0 until c) yield {
          val vals = for (ky <- 0 until poolSize; kx <- 0 until poolSize) yield grid(yo * stride + ky)(xo * stride + kx)(ch)
          if (isAvg) clampSigned(divAvgInt(vals.sum, denom, it.bitWidth, rounding), it.bitWidth)
          else vals.max
        }
        IntTensor(nextShape, out, it.bitWidth)

      case ft: FloatTensor =>
        val grid = toGrid3DFloat(ft, hIn, wIn, c)
        val useFp32Acc = ft.mantBits > 4
        val out = for (yo <- 0 until hOut; xo <- 0 until wOut; ch <- 0 until c) yield {
          val vals = for (ky <- 0 until poolSize; kx <- 0 until poolSize) yield grid(yo * stride + ky)(xo * stride + kx)(ch)
          if (!isAvg) {
            vals.reduceLeft((a, b) => if (gt(a, b)) a else b)
          } else if (useFp32Acc) {
            val widened = vals.foldLeft(PZERO)((acc, v) => fadd(acc, widenToFp32(v, ft.expBits, ft.mantBits), 8, 23))
            roundFromFp32(divAvgFloat(widened, denom, 8, 23), ft.expBits, ft.mantBits)
          } else {
            val summed = vals.foldLeft(PZERO)((acc, v) => fadd(acc, v, ft.expBits, ft.mantBits))
            divAvgFloat(summed, denom, ft.expBits, ft.mantBits)
          }
        }
        FloatTensor(nextShape, out, ft.expBits, ft.mantBits)
    }
    (nextShape, nextTensor)
  }

  def evalPool1D(
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    poolSize: Int,
    stride: Int,
    isAvg: Boolean,
    rounding: RoundingMode
  ): (Seq[Int], ReplicaTensor) = {
    val lIn       = curShape(0)
    val c         = if (curShape.length >= 2) curShape(1) else 1
    val lOut      = (lIn - poolSize) / stride + 1
    val nextShape = Seq(lOut, c)

    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val raw = it.asInts
        val out = for (pos <- 0 until lOut; ch <- 0 until c) yield {
          val vals = for (kk <- 0 until poolSize) yield raw((pos * stride + kk) * c + ch)
          if (isAvg) clampSigned(divAvgInt(vals.sum, poolSize, it.bitWidth, rounding), it.bitWidth)
          else vals.max
        }
        IntTensor(nextShape, out, it.bitWidth)

      case ft: FloatTensor =>
        val raw = ft.asFloats
        val useFp32Acc = ft.mantBits > 4
        val out = for (pos <- 0 until lOut; ch <- 0 until c) yield {
          val vals = for (kk <- 0 until poolSize) yield raw((pos * stride + kk) * c + ch)
          if (!isAvg) {
            vals.reduceLeft((a, b) => if (gt(a, b)) a else b)
          } else if (useFp32Acc) {
            val widened = vals.foldLeft(PZERO)((acc, v) => fadd(acc, widenToFp32(v, ft.expBits, ft.mantBits), 8, 23))
            roundFromFp32(divAvgFloat(widened, poolSize, 8, 23), ft.expBits, ft.mantBits)
          } else {
            val summed = vals.foldLeft(PZERO)((acc, v) => fadd(acc, v, ft.expBits, ft.mantBits))
            divAvgFloat(summed, poolSize, ft.expBits, ft.mantBits)
          }
        }
        FloatTensor(nextShape, out, ft.expBits, ft.mantBits)
    }
    (nextShape, nextTensor)
  }

  def evalAluAdd(inputs: Seq[Int], curShape: Seq[Int], nodeOutputs: Seq[ReplicaTensor]): (Seq[Int], ReplicaTensor) = {
    require(inputs.length == 2, s"Add requires 2 inputs (got ${inputs.length})")
    val ta = nodeOutputs(inputs(0))
    val tb = nodeOutputs(inputs(1))
    val nextTensor: ReplicaTensor = (ta, tb) match {
      case (fa: FloatTensor, fb: FloatTensor) =>
        FloatTensor(curShape, LayerReplicas.add(fa.asFloats, fb.asFloats, fa.expBits, fa.mantBits), fa.expBits, fa.mantBits)
      case (ia: IntTensor, ib: IntTensor) =>
        val out = ia.asInts.zip(ib.asInts).map { case (a, b) => wrapSigned(a + b, ia.bitWidth) }
        IntTensor(curShape, out, ia.bitWidth)
      case _ =>
        throw new IllegalArgumentException("FoldedHandlers.evalAluAdd: mismatched tensor types")
    }
    (curShape, nextTensor)
  }

  def evalAluLeakyRelu(lr: LeakyReLU, curTensor: ReplicaTensor, curShape: Seq[Int]): (Seq[Int], ReplicaTensor) = {
    val nextTensor: ReplicaTensor = curTensor match {
      case it: IntTensor =>
        val out = it.asInts.map(v => if (v < 0) wrapSigned(v >> lr.shift, it.bitWidth) else v)
        IntTensor(curShape, out, it.bitWidth)
      case ft: FloatTensor =>
        val out = ft.asFloats.map(v => if (v.s) scaleFloatExp(v, lr.shift, ft.expBits, ft.mantBits) else v)
        FloatTensor(curShape, out, ft.expBits, ft.mantBits)
    }
    (curShape, nextTensor)
  }

  def evalLayerNorm(
    ln: LayerNorm1D,
    curTensor: ReplicaTensor,
    curShape: Seq[Int],
    p: FoldedLayerParams
  ): (Seq[Int], ReplicaTensor) = {
    val feat = ln.features
    val ft   = curTensor.asInstanceOf[FloatTensor]
    val gamma = (0 until feat).map { i =>
      val v = if (i < p.gammaDouble.length) p.gammaDouble(i) else 1.0
      fromDouble(v, ft.expBits, ft.mantBits)
    }
    val beta = (0 until feat).map { i =>
      val v = if (i < p.betaDouble.length) p.betaDouble(i) else 0.0
      fromDouble(v, ft.expBits, ft.mantBits)
    }
    val out = LayerReplicas.layerNorm1D(ft.asFloats, feat, gamma, beta, ft.expBits, ft.mantBits)
    (curShape, FloatTensor(curShape, out, ft.expBits, ft.mantBits))
  }
}
