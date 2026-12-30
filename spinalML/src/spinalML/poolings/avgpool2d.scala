// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.poolings

import spinal.core._
import spinal.lib._
import spinal.lib.fsm._
import spinalML.tensors.Tensor
import spinalML.ops.{repack, RequantizeMath}
import spinalML.memory.LineBuffer2D
import spinalML.{RoundingConfig, RoundingMode}

/**
 * AvgPool2DOp: 2D Average Pooling with multi-channel support.
 * Input A: shape [H, W, C], lanes = 1 (one element per beat, row-major [H][W][C])
 * Output C: shape [H_out, W_out, C], lanes = C (one pooled pixel per beat)
 * H_out = (H - K) / stride + 1, W_out = (W - K) / stride + 1
 * Division by K*K uses a zero-DSP shift when isPow2(K*K) and a precomputed
 * reciprocal multiply-shift / float inverse constant otherwise.
 */
case class AvgPool2DOp[T <: Data](dataType: HardType[T], H: Int, W: Int, C: Int, K: Int, stride: Int,
                                  rounding: RoundingMode = RoundingConfig.current) extends Component {
  require(H >= K && W >= K, "Image dimensions must be >= kernel size")
  require(C >= 1 && stride >= 1)
  require(K >= 1, "K must be >= 1 for AvgPool")

  val H_out = (H - K) / stride + 1
  val W_out = (W - K) / stride + 1
  val totalWindows = H_out * W_out
  val depth = W * C
  val windowElems = K * K
  val shift = log2Up(windowElems)
  val isPow2Window = isPow2(windowElems)
  // ACT-03: beats left over after the last emitted window. They belong to the
  // current image and MUST be drained before the next frame starts, otherwise
  // the next image is consumed from a mid-image counter state.
  val yLast = (K - 1) + (H_out - 1) * stride
  val xLast = (K - 1) + (W_out - 1) * stride
  val residue = H * W * C - (yLast * W + xLast + 1) * C

  val io = new Bundle {
    val a = slave(Tensor(dataType, Seq(H, W, C), lanes = 1))
    val c = master(Tensor(dataType, Seq(H_out, W_out, C), lanes = C))
  }

  // Line buffers: buffer i delays its input by (i+1) full rows (depth beats each)
  val lineBuffers: Seq[LineBuffer2D[T]] = {
    val bufs = scala.collection.mutable.ArrayBuffer[LineBuffer2D[T]]()
    for (i <- 0 until K - 1) {
      val lb = LineBuffer2D(dataType, depth)
      lb.io.push.payload := (if (i == 0) io.a.stream.payload(0) else bufs(i - 1).io.pop.payload)
      lb.io.push.valid := io.a.stream.fire
      bufs += lb
    }
    bufs.toSeq
  }

  // Column assembly: partial latches per beat (channel index fastest)
  val tempVecs = Vec.fill(K)(Vec(Reg(dataType), C))
  tempVecs.foreach(_.foreach(r => r.init(r.getZero.asInstanceOf[T])))

  // Sliding window registers [K rows][K*C per row], shifts left by C on every pixel completion
  val winRegs = Vec.fill(K)(Vec(Reg(dataType), K * C))
  winRegs.foreach(_.foreach(r => r.init(r.getZero.asInstanceOf[T])))

  val chCnt = Counter(C)
  val xCnt = Counter(W)
  val yCnt = Counter(H)
  val outCnt = Counter(totalWindows)

  // Combinational column vector: row r = image row y-(K-1-r), column x
  val currentPixels = Vec.fill(K)(Vec(dataType, C))
  for (r <- 0 until K) {
    for (ch <- 0 until C - 1) {
      currentPixels(r)(ch) := tempVecs(r)(ch)
    }
    if (r == K - 1) {
      currentPixels(r)(C - 1) := io.a.stream.payload(0)
    } else {
      currentPixels(r)(C - 1) := lineBuffers(K - 2 - r).io.pop.payload
    }
  }

  def buildAdderTree(nodes: Seq[Data]): Data = {
    if (nodes.length == 1) return nodes.head
    val nextLevel = nodes.grouped(2).map {
      case Seq(a) => a
      case Seq(a, b) =>
        (a, b) match {
          case (valA: SInt, valB: SInt) => valA + valB
          case (valA: UInt, valB: UInt) => valA + valB
          case (valA: spinalML.dtypes.FloatML, valB: spinalML.dtypes.FloatML) => spinalML.utils.Float.add(valA, valB)
          case _ => throw new Exception("Type not supported in buildAdderTree")
        }
    }.toSeq
    buildAdderTree(nextLevel)
  }

  for (ch <- 0 until C) {
    val nodes = for (r <- 0 until K; k <- 0 until K) yield winRegs(r)(k * C + ch)
    nodes.head match {
      case _: SInt =>
        val width = dataType.getBitsWidth
        val resizedNodes = nodes.map(_.asInstanceOf[SInt].resize(width + shift))
        val acc = buildAdderTree(resizedNodes).asInstanceOf[SInt]
        io.c.stream.payload(ch).assignFrom(
          RequantizeMath.divByConstSInt(acc, windowElems, width, rounding).asInstanceOf[T])
      case _: UInt =>
        val width = dataType.getBitsWidth
        val resizedNodes = nodes.map(_.asInstanceOf[UInt].resize(width + shift))
        val acc = buildAdderTree(resizedNodes).asInstanceOf[UInt]
        io.c.stream.payload(ch).assignFrom(
          RequantizeMath.divByConstUInt(acc, windowElems, width, rounding).asInstanceOf[T])
      case f: spinalML.dtypes.FloatML =>
        val acc = buildAdderTree(nodes).asInstanceOf[spinalML.dtypes.FloatML]
        val avg = if (isPow2Window) {
          val res = spinalML.dtypes.FloatML(f.expBits, f.mantBits)
          res.sign := acc.sign
          res.mantissa := acc.mantissa
          val shiftedExp = acc.exponent.intoSInt - shift
          when(shiftedExp <= 0 || acc.exponent === 0) {
            res.exponent := 0
            res.mantissa := 0
            res.sign := False
          } otherwise {
            res.exponent := shiftedExp.asUInt.resized
          }
          res
        } else {
          spinalML.utils.Float.mul(acc, RequantizeMath.floatInvConst(windowElems, f.expBits, f.mantBits))
        }
        io.c.stream.payload(ch).assignFrom(avg.asInstanceOf[T])
      case _ =>
        throw new Exception("Data type not supported for AvgPool")
    }
  }

  // Output grid: a window is emitted at pixel (y, x) iff it lands exactly on an
  // output position: x = K-1 + i*stride, y = K-1 + j*stride, within the image bounds.
  val colBoundary = chCnt.willOverflowIfInc
  val xAligned = (xCnt.value % stride) === (K - 1) % stride
  val yAligned = (yCnt.value % stride) === (K - 1) % stride
  val windowReady = (xCnt.value >= K - 1) && (yCnt.value >= K - 1)
  val emitWindow = colBoundary && xAligned && yAligned && windowReady

  io.a.stream.ready := False
  io.c.stream.valid := False

  val fsm = new StateMachine {

    val stateFill: State = new State with EntryPoint {
      whenIsActive {
        io.a.stream.ready := True
        when(io.a.stream.fire) {
          tempVecs(K - 1)(chCnt.value) := io.a.stream.payload(0)
          for (i <- 0 until K - 1) {
            tempVecs(K - 2 - i)(chCnt.value) := lineBuffers(i).io.pop.payload
          }

          chCnt.increment()
          when(colBoundary) {
            xCnt.increment()
            when(xCnt.willOverflowIfInc) { yCnt.increment() }

            for (r <- 0 until K) {
              for (i <- 0 until K * C - C) {
                winRegs(r)(i) := winRegs(r)(i + C)
              }
              for (ch <- 0 until C) {
                winRegs(r)(K * C - C + ch) := currentPixels(r)(ch)
              }
            }

            when(emitWindow) {
              goto(stateOutput)
            }
          }
        }
      }
    }

    val stateOutput: State = new State {
      whenIsActive {
        io.c.stream.valid := True

        when(io.c.stream.ready) {
          outCnt.increment()
          when(outCnt.willOverflowIfInc) {
            if (residue > 0) goto(statePurge) else goto(stateDone)
          } otherwise {
            goto(stateFill)
          }
        }
      }
    }

    // Drain the per-frame tail ignored by the last window (ACT-03). The line
    // buffers keep shifting (they are fed by stream.fire): the tail is real
    // image data needed by the delay lines when the next frame starts. Only the
    // position counters are held until stateDone clears them.
    val purgeCounter = Counter(residue max 1)
    val statePurge: State = if (residue > 0) new State {
      whenIsActive {
        io.a.stream.ready := True
        when(io.a.stream.fire) {
          purgeCounter.increment()
          when(purgeCounter.willOverflowIfInc) {
            goto(stateDone)
          }
        }
      }
    } else null

    val stateDone: State = new State {
      whenIsActive {
        chCnt.clear()
        xCnt.clear()
        yCnt.clear()
        outCnt.clear()
        goto(stateFill)
      }
    }
  }
}

object avgpool2d {
  def apply[T <: Data](a: Tensor[T], poolSize: Int, stride: Int,
                       rounding: RoundingMode = RoundingConfig.current): Tensor[T] = {
    require(a.shape.length >= 2 && a.shape.length <= 3, "AvgPool2D expects a 2D [H, W] or 3D [H, W, channels] tensor")
    val C = if (a.shape.length == 3) a.shape(2) else 1
    val in = if (a.lanes != 1) repack(a, 1) else a

    val comp = AvgPool2DOp(in.dataType, in.shape(0), in.shape(1), C, poolSize, stride, rounding)
    comp.io.a <> in
    comp.io.c
  }
}
