// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinal.lib.bus.amba4.axi.sim.{AxiMemorySim, AxiMemorySimConfig}
import spinalML.dtypes.{FloatML, BF16, I8}
import spinalML.examples.ResidualMLPTemplate

/**
 * DAG topology through the high-level API: explicit Add / Concat merge nodes
 * referencing earlier graph nodes, with automatic fan-out taps.
 *
 * The residual golden values are ReLU(X + 0.5 * ReLU(X)) with an identity
 * first dense layer, verified against the Python goldens (BF16-exact).
 */
class DagTopologyTest extends AnyFunSuite {
  val axiConfig = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)

  def bf16Bits(f: Float): Int = (java.lang.Float.floatToIntBits(f) >>> 16) & 0xFFFF

  def word(elems: Seq[Int]): BigInt =
    elems.zipWithIndex.foldLeft(BigInt(0))((acc, e) => acc | (BigInt(e._1 & 0xFFFF) << (16 * e._2)))

  def getFloat(p: Data): Float = {
    val f = p.asInstanceOf[FloatML]
    val bits = ((if (f.sign.toBoolean) 1 else 0) << 15) | ((f.exponent.toInt & 0xFF) << 7) | (f.mantissa.toInt & 0x7F)
    java.lang.Float.intBitsToFloat(bits << 16)
  }

  test("ResidualMLPTemplate compilation") {
    SpinalConfig().generateVerilog(ResidualMLPTemplate(axiConfig))
  }

  test("Concat DAG compilation") {
    val g = DagGraph(Seq(2, 4)) { x =>
      val h = x.linear(outFeatures = 4).relu().linear(outFeatures = 4)
      x.concat(h)
    }
    SpinalConfig().generateVerilog(
      Sequential(
        globalDataType = BF16(),
        inputShape = g.inputShape,
        layers = g.layers,
        layerInputs = g.layerInputs,
        axiConfig = axiConfig
      )
    )
  }

  test("Diverging multi-branch DAG compilation on Sequential (Dataflow)") {
    val g = DagGraph(Seq(2, 4)) { x =>
      val h  = x.linear(outFeatures = 4)
      val b1 = h.linear(outFeatures = 4).relu()
      val b2 = h.linear(outFeatures = 4)
      b1 + b2
    }
    SpinalConfig().generateVerilog(
      Sequential(
        globalDataType = BF16(),
        inputShape = g.inputShape,
        layers = g.layers,
        layerInputs = g.layerInputs,
        axiConfig = axiConfig
      )
    )
  }

  test("DAG validation: forward reference rejected") {
    intercept[Exception] {
      DagGraph(
        inputShape = Seq(2, 4),
        nodes = Seq(
          DagNode(id = 1, spec = Linear(inFeatures = 4, outFeatures = 4), inputs = Seq(0)),
          DagNode(id = 2, spec = Add(), inputs = Seq(2, 1))
        )
      )
    }
  }

  test("DAG validation: dtype mismatch rejected") {
    intercept[Exception] {
      val g = DagGraph(Seq(2, 4)) { x =>
        val h = x.cast(targetType = I8()).linear(outFeatures = 4)
        x + h
      }
      Sequential(
        globalDataType = BF16(),
        inputShape = g.inputShape,
        layers = g.layers,
        layerInputs = g.layerInputs,
        axiConfig = axiConfig
      )
    }
  }

  test("DAG validation: shape mismatch on Add rejected") {
    intercept[Exception] {
      DagGraph(Seq(2, 4)) { x =>
        val h = x.linear(outFeatures = 5)
        x + h
      }
    }
  }

  test("DAG validation: Add/Concat rejected inside flat Seq[LayerSpec]") {
    intercept[IllegalArgumentException] {
      DagGraph.fromSequential(Seq(2, 4), Seq(Linear(4, 4), Add()))
    }
  }

  test("ModelReplica DagHandlers.evalConcat supports axis=0 and axis=-1 for IntTensor and FloatTensor") {
    import spinalML.replica.{FloatTensor, IntTensor}
    import spinalML.replica.HWArithmetic.fromDouble
    import spinalML.replica.handlers.DagHandlers

    // IntTensor: [2, 2, 2] and [2, 2, 1] -> axis=-1 yields [2, 2, 3]
    val ia = IntTensor(Seq(2, 2, 2), Seq(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L), 8)
    val ib = IntTensor(Seq(2, 2, 1), Seq(9L, 10L, 11L, 12L), 8)
    val (shChI, outChI) = DagHandlers.evalConcat(Concat(axis = -1), Seq(0, 1), ia.shape, Seq(ia, ib))
    assert(shChI == Seq(2, 2, 3))
    assert(outChI.asInts == Seq(1L, 2L, 9L, 3L, 4L, 10L, 5L, 6L, 11L, 7L, 8L, 12L))

    // IntTensor: axis=0 yields [4, 2, 2]
    val (sh0I, out0I) = DagHandlers.evalConcat(Concat(axis = 0), Seq(0, 1), ia.shape, Seq(ia, ia))
    assert(sh0I == Seq(4, 2, 2))
    assert(out0I.asInts == ia.asInts ++ ia.asInts)

    // FloatTensor: [2, 2] and [2, 1] -> axis=-1 yields [2, 3]
    val fa = FloatTensor(Seq(2, 2), Seq(1.0, 2.0, 3.0, 4.0).map(fromDouble(_, 8, 7)), 8, 7)
    val fb = FloatTensor(Seq(2, 1), Seq(5.0, 6.0).map(fromDouble(_, 8, 7)), 8, 7)
    val (shChF, outChF) = DagHandlers.evalConcat(Concat(axis = -1), Seq(0, 1), fa.shape, Seq(fa, fb))
    assert(shChF == Seq(2, 3))
    assert(outChF.toDoubles == Seq(1.0, 2.0, 5.0, 3.0, 4.0, 6.0))

    // Unsupported middle axis rejected
    intercept[IllegalArgumentException] {
      DagHandlers.evalConcat(Concat(axis = 1), Seq(0, 1), ia.shape, Seq(ia, ia))
    }
  }

  test("Residual MLP SoC runtime golden (skip connection, BF16 [2,4])") {
    SimConfig.withVerilator.compile(ResidualMLPTemplate(axiConfig)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)

      val memorySim = AxiMemorySim(
        axi = dut.io.axiMaster,
        clockDomain = dut.clockDomain,
        config = AxiMemorySimConfig(maxOutstandingReads = 8)
      )
      memorySim.start()

      // X = [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 0.25, -2.0]]
      val imgBase = 0x1000
      val xWords = Seq(
        Seq(1.0f, 2.0f, 3.0f, 4.0f),
        Seq(-1.0f, 0.5f, 0.25f, -2.0f)
      ).map(row => word(row.map(bf16Bits)))
      for ((w, i) <- xWords.zipWithIndex) memorySim.memory.writeBigInt(imgBase + i * 8, w, 8)

      // Weights region in declaration order:
      // Dense1 W [4][4] identity, Dense1 b zeros,
      // Dense2 W [4][4] = 0.5 * identity, Dense2 b zeros
      // (stored [outFeatures, inFeatures], one row per AXI beat)
      val weightBase = 0x2000
      val zero = bf16Bits(0.0f)
      val half = bf16Bits(0.5f)
      var addr = weightBase
      def put(wordElems: Seq[Int]): Unit = {
        memorySim.memory.writeBigInt(addr, word(wordElems), 8)
        addr += 8
      }
      for (n <- 0 until 4) put(Seq.tabulate(4)(k => if (k == n) bf16Bits(1.0f) else zero))
      put(Seq(zero, zero, zero, zero))
      for (n <- 0 until 4) put(Seq.tabulate(4)(k => if (k == n) half else zero))
      put(Seq(zero, zero, zero, zero))

      def writeAxiLite(addrL: BigInt, data: BigInt) = {
        dut.io.ctrlBus.aw.valid #= true
        dut.io.ctrlBus.aw.payload.addr #= addrL
        dut.io.ctrlBus.w.valid #= true
        dut.io.ctrlBus.w.payload.data #= data
        dut.io.ctrlBus.w.payload.strb #= 0xF
        dut.io.ctrlBus.b.ready #= true

        dut.clockDomain.waitSamplingWhere(dut.io.ctrlBus.aw.ready.toBoolean && dut.io.ctrlBus.w.ready.toBoolean)
        dut.io.ctrlBus.aw.valid #= false
        dut.io.ctrlBus.w.valid #= false
        dut.clockDomain.waitSamplingWhere(dut.io.ctrlBus.b.valid.toBoolean)
        dut.io.ctrlBus.b.ready #= false
        dut.clockDomain.waitSampling()
      }

      dut.io.ctrlBus.aw.valid #= false
      dut.io.ctrlBus.w.valid #= false
      dut.io.ctrlBus.ar.valid #= false
      dut.io.ctrlBus.r.ready #= false
      dut.io.ctrlBus.b.ready #= false
      dut.io.outStream.stream.ready #= true

      dut.clockDomain.waitSampling(5)

      writeAxiLite(0x08, imgBase)
      writeAxiLite(0x0C, weightBase)
      writeAxiLite(0x00, 1)

      val expected = Seq(1.5f, 3.0f, 4.5f, 6.0f, 0.0f, 0.75f, 0.375f, 0.0f)
      val collected = scala.collection.mutable.ArrayBuffer[Float]()
      var timeout = 0
      while (collected.length < expected.length && timeout < 100000) {
        if (dut.io.outStream.stream.valid.toBoolean && dut.io.outStream.stream.ready.toBoolean) {
          collected += getFloat(dut.io.outStream.stream.payload(0))
        }
        dut.clockDomain.waitSampling()
        timeout += 1
      }

      assert(timeout < 100000, s"Timeout: collected ${collected.length}/${expected.length}")
      assert(collected.toSeq == expected, s"Expected $expected, got $collected")
    }
  }
}
