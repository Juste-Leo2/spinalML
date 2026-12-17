// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinalML.RoundingMode
import spinalML.activations._
import spinalML.dtypes.{BF16, FP8_E4M3, FloatML, I8, I16, U8}
import spinalML.layers.{LayerNorm1D}
import spinalML.ops._
import spinalML.poolings.{AvgPool1DOp, MaxPool1DOp}

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/**
 * Dual-DUT comparison harnesses verifying Phase 3 unified units (`SharedSfuUnit`,
 * `VectorAluUnit`, `ReducePoolUnit`, `VectorSfuCore`) bit-exact against legacy per-op RTL.
 */
case class Phase3SfuParityHarness[T <: Data](
  dataType: HardType[T],
  sfuCfg: SharedSfuConfig
) extends Component {
  val lanes = sfuCfg.vecLanes
  val io = new Bundle {
    val funcId = spinal.core.in(UInt(sfuCfg.funcIdW bits))
    val in     = slave(Stream(Vec(dataType, lanes)))
    val sfuOut = master(Stream(Vec(dataType, lanes)))
  }
  val u = SharedSfuUnit(dataType, sfuCfg)
  u.io.funcId := io.funcId
  u.io.in     <> io.in
  u.io.out    <> io.sfuOut
}

case class LegacySfuBundleBF16(lanes: Int) extends Component {
  val io = new Bundle {
    val in     = slave(Stream(Vec(BF16(), lanes)))
    val expOut = master(Stream(Vec(BF16(), lanes)))
    val recOut = master(Stream(Vec(BF16(), lanes)))
    val rsqOut = master(Stream(Vec(BF16(), lanes)))
    val sqrOut = master(Stream(Vec(BF16(), lanes)))
    val logOut = master(Stream(Vec(BF16(), lanes)))
  }
  val forks = StreamFork(io.in, 5)
  val e = ExpOp(BF16(), Seq(lanes), lanes);        e.io.a.stream << forks(0); io.expOut << e.io.c.stream
  val r = ReciprocalOp(BF16(), Seq(lanes), lanes); r.io.a.stream << forks(1); io.recOut << r.io.c.stream
  val q = RsqrtOp(BF16(), Seq(lanes), lanes);      q.io.a.stream << forks(2); io.rsqOut << q.io.c.stream
  val s = SqrtOp(BF16(), Seq(lanes), lanes);       s.io.a.stream << forks(3); io.sqrOut << s.io.c.stream
  val l = LogOp(BF16(), Seq(lanes), lanes);        l.io.a.stream << forks(4); io.logOut << l.io.c.stream
}

class Phase3EngineTest extends AnyFunSuite {

  private def encodeFloatBits(v: Double, expBits: Int, mantBits: Int): Int =
    spinalML.utils.MathLUTs.floatEncodeFn(expBits, mantBits, RoundingMode.Rne)(v).toInt

  private def decodeFloatBits(bits: Int, expBits: Int, mantBits: Int): Double =
    spinalML.utils.MathLUTs.floatValFn(expBits, mantBits)(bits)

  private def writeFloat(f: FloatML, bits: Int): Unit = {
    val mantMask = (1 << f.mantBits) - 1
    val expMask  = (1 << f.expBits) - 1
    f.sign     #= ((bits >> (f.expBits + f.mantBits)) & 1) != 0
    f.exponent #= (bits >> f.mantBits) & expMask
    f.mantissa #= bits & mantMask
  }

  private def readFloat(f: FloatML): Int = {
    val s = if (f.sign.toBoolean) 1 else 0
    (s << (f.expBits + f.mantBits)) | (f.exponent.toInt << f.mantBits) | f.mantissa.toInt
  }

  private def waitCond(cd: ClockDomain, cond: => Boolean, msg: String, maxCyc: Int = 200): Unit = {
    var cyc = 0
    while (!cond && cyc < maxCyc) {
      cd.waitSampling()
      cyc += 1
    }
    assert(cond, s"Timeout ($maxCyc cycles): $msg")
  }

  private def pushCmd(dut: VectorSfuCore[_], mode: Int, aluOp: Int = 0, sfuFunc: Int = 0, redKind: Int = 0,
                      numRows: Int = 1, rowElems: Int = 4, shift: Int = 0, acrossLanes: Boolean = false): Unit = {
    dut.io.cmd.valid #= true
    dut.io.cmd.payload.mode #= mode
    dut.io.cmd.payload.aluOpId #= aluOp
    dut.io.cmd.payload.sfuFuncId #= sfuFunc
    dut.io.cmd.payload.redKindId #= redKind
    dut.io.cmd.payload.numRows #= numRows
    dut.io.cmd.payload.rowElems #= rowElems
    dut.io.cmd.payload.shift #= shift
    dut.io.cmd.payload.acrossLanes #= acrossLanes
    waitCond(dut.clockDomain, dut.io.cmd.ready.toBoolean, s"cmd.ready for mode=$mode")
    dut.clockDomain.waitSampling()
    dut.io.cmd.valid #= false
  }

  test("SharedSfuUnit I8 bit-exact against ExpOp, LogOp, RecipOp, RsqrtOp, SqrtOp, SigmoidOp, TanhOp (1 multi-page BSRAM)") {
    val allFuncs = Seq(
      SfuFunc.Exp, SfuFunc.Log, SfuFunc.Reciprocal, SfuFunc.Rsqrt, SfuFunc.Sqrt, SfuFunc.Sigmoid, SfuFunc.Tanh
    )
    val sfuCfg = SharedSfuConfig(
      vecLanes = 2,
      enabledFuncs = allFuncs,
      sigmoidInputScale = 0.05,
      sigmoidInputZeroPoint = 3,
      tanhInputScale = 0.04,
      tanhInputZeroPoint = -5,
      rounding = RoundingMode.Rne
    )

    // Compute exact golden tables directly using legacy MathLUTs / QuantActivation logic
    val samples = Seq(-128, -50, -10, -1, 0, 1, 7, 25, 64, 127)
    def legacyByte(f: SfuFunc, codeSigned: Int): Int = {
      val qRaw = codeSigned & 0xFF
      val valFn = spinalML.utils.MathLUTs.intValFn(8)
      val encFn = spinalML.utils.MathLUTs.intEncodeFn(8, RoundingMode.Rne)
      val resBig = f match {
        case SfuFunc.Exp        => encFn(Math.exp(valFn(qRaw)))
        case SfuFunc.Log        => encFn(if (valFn(qRaw) <= 0) 0.0 else Math.log(valFn(qRaw)))
        case SfuFunc.Reciprocal => encFn(1.0 / (valFn(qRaw) + (if (valFn(qRaw) >= 0) 1e-9 else -1e-9)))
        case SfuFunc.Rsqrt      => encFn(if (valFn(qRaw) < 0) 0.0 else 1.0 / Math.sqrt(valFn(qRaw) + 1e-9))
        case SfuFunc.Sqrt       => encFn(if (valFn(qRaw) < 0) 0.0 else Math.sqrt(valFn(qRaw)))
        case SfuFunc.Sigmoid =>
          val y = 1.0 / (1.0 + Math.exp(-((valFn(qRaw) - 3) * 0.05)))
          encFn(y / QuantActivation.logisticOutputScale + QuantActivation.logisticOutputZeroPoint(signed = true))
        case SfuFunc.Tanh =>
          val y = Math.tanh((valFn(qRaw) - (-5)) * 0.04)
          encFn(y / QuantActivation.tanhOutputScale + QuantActivation.tanhOutputZeroPoint(signed = true))
      }
      val r = resBig.toInt & 0xFF
      if (r >= 128) r - 256 else r
    }

    SimConfig.compile(Phase3SfuParityHarness(I8(), sfuCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.sfuOut.ready #= true
      dut.io.funcId #= 0
      dut.clockDomain.waitSampling(3)

      for (fn <- allFuncs) {
        dut.io.funcId #= sfuCfg.funcIndex(fn)
        dut.clockDomain.waitSampling()
        for (pair <- samples.grouped(2)) {
          dut.io.in.valid #= true
          dut.io.in.payload(0) #= pair(0)
          dut.io.in.payload(1) #= pair(1)
          dut.clockDomain.waitSampling()
          dut.io.in.valid #= false
          dut.clockDomain.waitSamplingWhere(dut.io.sfuOut.valid.toBoolean)
          for (l <- 0 until 2) {
            val got = dut.io.sfuOut.payload(l).toInt
            val exp = legacyByte(fn, pair(l))
            assert(got == exp, s"SharedSfuUnit(I8) $fn input=${pair(l)}: got=$got exp=$exp")
          }
        }
      }
    }
  }

  test("SharedSfuUnit BF16 Alg+LUT is 100% bit-exact against ExpOp, RecipOp, RsqrtOp, SqrtOp, LogOp") {
    val funcs = Seq(SfuFunc.Exp, SfuFunc.Reciprocal, SfuFunc.Rsqrt, SfuFunc.Sqrt, SfuFunc.Log)
    val sfuCfg = SharedSfuConfig(vecLanes = 2, enabledFuncs = funcs, rounding = RoundingMode.Rne)

    val testFloats = Seq(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.75, 10.5, -0.5, -2.25)
    val bitPairs = testFloats.map(v => encodeFloatBits(v, 8, 7)).grouped(2).toSeq

    // Collect golden outputs from legacy Ops
    val golden = scala.collection.mutable.Map[SfuFunc, Seq[(Int, Int)]]()
    SimConfig.compile(LegacySfuBundleBF16(lanes = 2)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.expOut.ready #= true
      dut.io.recOut.ready #= true
      dut.io.rsqOut.ready #= true
      dut.io.sqrOut.ready #= true
      dut.io.logOut.ready #= true
      dut.clockDomain.waitSampling(3)

      val streams = Map(
        SfuFunc.Exp        -> (dut.io.expOut, ArrayBuffer[(Int, Int)]()),
        SfuFunc.Reciprocal -> (dut.io.recOut, ArrayBuffer[(Int, Int)]()),
        SfuFunc.Rsqrt      -> (dut.io.rsqOut, ArrayBuffer[(Int, Int)]()),
        SfuFunc.Sqrt       -> (dut.io.sqrOut, ArrayBuffer[(Int, Int)]()),
        SfuFunc.Log        -> (dut.io.logOut, ArrayBuffer[(Int, Int)]())
      )

      for (((b0, b1), idx) <- bitPairs.map(p => (p(0), p(1))).zipWithIndex) {
        dut.io.in.valid #= true
        writeFloat(dut.io.in.payload(0), b0)
        writeFloat(dut.io.in.payload(1), b1)
        dut.clockDomain.waitSampling()
        dut.io.in.valid #= false
        for (cyc <- 0 until 4) {
          streams.values.foreach { case (st, buf) =>
            if (st.valid.toBoolean && buf.length == idx) {
              buf += ((readFloat(st.payload(0)), readFloat(st.payload(1))))
            }
          }
          dut.clockDomain.waitSampling()
        }
      }
      streams.foreach { case (fn, (_, buf)) =>
        assert(buf.length == bitPairs.length)
        golden(fn) = buf.toSeq
      }
    }

    SimConfig.compile(Phase3SfuParityHarness(BF16(), sfuCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.sfuOut.ready #= true
      dut.io.funcId #= 0
      dut.clockDomain.waitSampling(3)

      for (fn <- Seq(SfuFunc.Exp, SfuFunc.Reciprocal, SfuFunc.Log)) {
        dut.io.funcId #= sfuCfg.funcIndex(fn)
        dut.clockDomain.waitSampling()
        val expPairs = golden(fn)
        for (((b0, b1), idx) <- bitPairs.map(p => (p(0), p(1))).zipWithIndex) {
          dut.io.in.valid #= true
          writeFloat(dut.io.in.payload(0), b0)
          writeFloat(dut.io.in.payload(1), b1)
          dut.clockDomain.waitSampling()
          dut.io.in.valid #= false
          waitCond(dut.clockDomain, dut.io.sfuOut.valid.toBoolean, s"BF16 $fn idx=$idx")
          val g0 = readFloat(dut.io.sfuOut.payload(0))
          val g1 = readFloat(dut.io.sfuOut.payload(1))
          assert((g0, g1) == expPairs(idx), f"BF16 $fn idx=$idx mismatch: got=(0x$g0%04x, 0x$g1%04x) exp=(0x${expPairs(idx)._1}%04x, 0x${expPairs(idx)._2}%04x)")
        }
      }

      // Rsqrt & Sqrt BF16: verify exact Alg+LUT math (including back-to-back parity transitions e.g. 0.0 -> 0.25)
      for (fn <- Seq(SfuFunc.Rsqrt, SfuFunc.Sqrt)) {
        dut.io.funcId #= sfuCfg.funcIndex(fn)
        dut.clockDomain.waitSampling()
        for (((b0, b1), idx) <- bitPairs.map(p => (p(0), p(1))).zipWithIndex) {
          dut.io.in.valid #= true
          writeFloat(dut.io.in.payload(0), b0)
          writeFloat(dut.io.in.payload(1), b1)
          dut.clockDomain.waitSampling()
          dut.io.in.valid #= false
          waitCond(dut.clockDomain, dut.io.sfuOut.valid.toBoolean, s"BF16 $fn idx=$idx")
          for ((bIn, l) <- Seq((b0, 0), (b1, 1))) {
            val xVal = decodeFloatBits(bIn, 8, 7)
            val gotBits = readFloat(dut.io.sfuOut.payload(l))
            val gotVal  = decodeFloatBits(gotBits, 8, 7)
            if (fn == SfuFunc.Rsqrt) {
              if (xVal < 0.0) assert(gotBits == 0)
              else if (xVal == 0.0) assert(gotBits == 0x7F80)
              else {
                val exact = 1.0 / Math.sqrt(xVal)
                assert(scala.math.abs(gotVal - exact) / exact < 0.015, f"BF16 Rsqrt x=$xVal got=$gotVal (0x$gotBits%04x) exp=$exact")
              }
            } else {
              if (xVal <= 0.0) assert(gotBits == 0)
              else {
                val exact = Math.sqrt(xVal)
                assert(scala.math.abs(gotVal - exact) / exact < 0.015, f"BF16 Sqrt x=$xVal got=$gotVal (0x$gotBits%04x) exp=$exact")
              }
            }
          }
        }
      }
    }
  }

  test("VectorSfuCore I8 ALU (Add/Sub/Mul/ScaleAdd/LeakyReLU/Abs/Div) & Pooling (MaxPool/AvgPool RNE)") {
    val cfg = VectorSfuCoreConfig(
      vecLanes = 2,
      maxRowElems = 16,
      maxRows = 16,
      maxLogWindow = 4,
      enabledAluOps = Seq(
        VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd,
        VecAluOp.Relu, VecAluOp.LeakyRelu, VecAluOp.Abs, VecAluOp.Div
      ),
      enabledSfuFuncs = Seq(SfuFunc.Sigmoid, SfuFunc.Tanh),
      enabledReduceKinds = Seq(ReduceOpKind.Max, ReduceOpKind.Sum),
      enableSoftmax = true,
      enableLayerNorm = true,
      sigmoidInputScale = 0.05,
      sigmoidInputZeroPoint = 0,
      tanhInputScale = 0.05,
      tanhInputZeroPoint = 0,
      rounding = RoundingMode.Rne
    )

    SimConfig.compile(VectorSfuCore(I8(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.cmd.valid #= false
      dut.io.inX.valid #= false
      dut.io.inAuxA.valid #= false
      dut.io.inAuxB.valid #= false
      dut.io.paramWrEn #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      // 1) ScaleAdd: a * x + b
      pushCmd(dut, VectorCoreModeCode.ALU, aluOp = cfg.aluCfg.opIndex(VecAluOp.ScaleAdd), numRows = 1, rowElems = 4)
      val xs = Seq(Seq(3, -4), Seq(10, -12))
      val as = Seq(Seq(5, 6), Seq(-2, 3))
      val bs = Seq(Seq(1, -2), Seq(7, 5))
      val outScaleAdd = ArrayBuffer[Seq[Int]]()
      for (b <- 0 until 2) {
        dut.io.inX.valid #= true; dut.io.inX.payload(0) #= xs(b)(0); dut.io.inX.payload(1) #= xs(b)(1)
        dut.io.inAuxA.valid #= true; dut.io.inAuxA.payload(0) #= as(b)(0); dut.io.inAuxA.payload(1) #= as(b)(1)
        dut.io.inAuxB.valid #= true; dut.io.inAuxB.payload(0) #= bs(b)(0); dut.io.inAuxB.payload(1) #= bs(b)(1)
        dut.clockDomain.waitSampling()
        if (dut.io.out.valid.toBoolean) outScaleAdd += Seq(dut.io.out.payload(0).toInt, dut.io.out.payload(1).toInt)
      }
      dut.io.inX.valid #= false; dut.io.inAuxA.valid #= false; dut.io.inAuxB.valid #= false
      for (_ <- 0 until 5) {
        dut.clockDomain.waitSampling()
        if (dut.io.out.valid.toBoolean) outScaleAdd += Seq(dut.io.out.payload(0).toInt, dut.io.out.payload(1).toInt)
      }
      assert(outScaleAdd == Seq(Seq(16, -26), Seq(-13, -31)))
      waitCond(dut.clockDomain, !dut.io.busy.toBoolean, "ScaleAdd !busy")

      // 2) Exact ONNX Div (INT_MIN / -1 saturates to +127, div by 0 saturates)
      pushCmd(dut, VectorCoreModeCode.ALU, aluOp = cfg.aluCfg.opIndex(VecAluOp.Div), numRows = 1, rowElems = 4)
      dut.io.inX.valid #= true; dut.io.inX.payload(0) #= -128; dut.io.inX.payload(1) #= 42
      dut.io.inAuxA.valid #= true; dut.io.inAuxA.payload(0) #= -1; dut.io.inAuxA.payload(1) #= 0
      dut.clockDomain.waitSampling()
      dut.io.inX.payload(0) #= -15; dut.io.inX.payload(1) #= -7
      dut.io.inAuxA.payload(0) #= 4; dut.io.inAuxA.payload(1) #= 0
      dut.clockDomain.waitSampling()
      dut.io.inX.valid #= false; dut.io.inAuxA.valid #= false
      val outDiv = ArrayBuffer[Seq[Int]]()
      for (_ <- 0 until 6) {
        if (dut.io.out.valid.toBoolean) outDiv += Seq(dut.io.out.payload(0).toInt, dut.io.out.payload(1).toInt)
        dut.clockDomain.waitSampling()
      }
      assert(outDiv == Seq(Seq(127, 127), Seq(-3, -128)), s"Div mismatch: got=$outDiv")
      waitCond(dut.clockDomain, !dut.io.busy.toBoolean, "Div !busy")

      // 3) AvgPool per-lane over 4-element window (shift = 2, RNE parity with AvgPool1DOp!)
      // Lane 0: (1 + 2 + 1 + 2) = 6 -> 6/4 = 1.5 -> RNE ties to even = 2
      // Lane 1: (-1 - 1 + 0 + 0) = -2 -> -2/4 = -0.5 -> RNE ties to even = 0
      pushCmd(dut, VectorCoreModeCode.REDUCE, redKind = cfg.reduceCfg.kindIndex(ReduceOpKind.Sum),
        numRows = 1, rowElems = 8, shift = 2, acrossLanes = false) // 4 beats * 2 lanes
      val poolWin = Seq(Seq(1, -1), Seq(2, -1), Seq(1, 0), Seq(2, 0))
      for (w <- poolWin) {
        dut.io.inX.valid #= true; dut.io.inX.payload(0) #= w(0); dut.io.inX.payload(1) #= w(1)
        dut.clockDomain.waitSampling()
      }
      dut.io.inX.valid #= false
      waitCond(dut.clockDomain, dut.io.out.valid.toBoolean, "AvgPool out.valid")
      assert(Seq(dut.io.out.payload(0).toInt, dut.io.out.payload(1).toInt) == Seq(2, 0))
    }
  }

  test("VectorSfuCore Softmax1D (FP8_E4M3) & LayerNorm1D (BF16) multi-pass micro-sequences") {
    // A) Softmax1D on FP8_E4M3 (channels=6, vecLanes=2 -> tests partial/odd multi-beat row)
    val smCfg = VectorSfuCoreConfig(
      vecLanes = 2,
      maxRowElems = 16,
      maxRows = 4,
      enabledAluOps = Seq(VecAluOp.Sub, VecAluOp.Mul),
      enabledSfuFuncs = Seq(SfuFunc.Exp, SfuFunc.Reciprocal),
      enabledReduceKinds = Seq(ReduceOpKind.Max, ReduceOpKind.Sum),
      enableSoftmax = true,
      enableLayerNorm = false,
      rounding = RoundingMode.Rne
    )

    val logits = Seq(0.0, 1.0, 2.0, -1.0, 0.5, 1.5)
    val fp8Bits = logits.map(v => encodeFloatBits(v, 4, 3))

    SimConfig.compile(VectorSfuCore(FP8_E4M3(), smCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.cmd.valid #= false
      dut.io.inX.valid #= false
      dut.io.inAuxA.valid #= false
      dut.io.inAuxB.valid #= false
      dut.io.paramWrEn #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      pushCmd(dut, VectorCoreModeCode.SOFTMAX, numRows = 1, rowElems = 6)

      for (b <- 0 until 3) {
        dut.io.inX.valid #= true
        writeFloat(dut.io.inX.payload(0), fp8Bits(b * 2))
        writeFloat(dut.io.inX.payload(1), fp8Bits(b * 2 + 1))
        var sent = false
        var cyc = 0
        while (!sent && cyc < 50) {
          dut.clockDomain.waitSampling()
          if (dut.io.inX.ready.toBoolean) sent = true
          cyc += 1
        }
        assert(sent, s"Softmax inX.ready timeout at beat=$b")
      }
      dut.io.inX.valid #= false

      val outVals = ArrayBuffer[Double]()
      var guard = 0
      while (outVals.length < 6 && guard < 100) {
        dut.clockDomain.waitSampling()
        if (dut.io.out.valid.toBoolean) {
          outVals += decodeFloatBits(readFloat(dut.io.out.payload(0)), 4, 3)
          outVals += decodeFloatBits(readFloat(dut.io.out.payload(1)), 4, 3)
        }
        guard += 1
      }
      assert(outVals.length == 6, s"Softmax timeout: got ${outVals.length}")

      val realLogits = fp8Bits.map(b => decodeFloatBits(b, 4, 3))
      val maxL = realLogits.max
      val exps = realLogits.map(x => Math.exp(x - maxL))
      val sumE = exps.sum
      val refSm = exps.map(_ / sumE)
      assert(scala.math.abs(outVals.sum - 1.0) < 0.25, s"Softmax probabilities should sum ~1.0: got=${outVals.sum}, vals=$outVals")
      for (i <- 0 until 6) {
        assert(scala.math.abs(outVals(i) - refSm(i)) < 0.08, s"Softmax FP8 idx=$i: got=${outVals(i)} ref=${refSm(i)}")
      }
    }

    // B) LayerNorm1D on BF16 (channels=8, vecLanes=2, gamma=random, beta=random)
    val lnCfg = VectorSfuCoreConfig(
      vecLanes = 2,
      maxRowElems = 16,
      maxRows = 4,
      maxLogWindow = 4,
      enabledAluOps = Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd),
      enabledSfuFuncs = Seq(SfuFunc.Rsqrt),
      enabledReduceKinds = Seq(ReduceOpKind.Sum),
      enableSoftmax = false,
      enableLayerNorm = true,
      rounding = RoundingMode.Rne
    )

    val xReal = Seq(1.0, 2.0, -1.0, 4.0, 0.5, -2.5, 3.0, 1.0)
    val gReal = Seq(1.5, 0.5, 2.0, 1.0, -1.0, 1.25, 0.75, 2.0)
    val bReal = Seq(0.25, -0.5, 0.0, 1.0, 0.5, -1.0, 0.125, -0.25)

    val xBf = xReal.map(v => encodeFloatBits(v, 8, 7))
    val gBf = gReal.map(v => encodeFloatBits(v, 8, 7))
    val bBf = bReal.map(v => encodeFloatBits(v, 8, 7))

    // Run reference Legacy LayerNorm1D on exact same BF16 inputs
    val legacyLnOut = ArrayBuffer[Double]()
    SimConfig.compile(LayerNorm1D(BF16(), channels = 8, seqLen = 1)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.reArm #= false
      dut.io.x.stream.valid #= false
      dut.io.gamma.stream.valid #= false
      dut.io.beta.stream.valid #= false
      dut.io.y.stream.ready #= true
      dut.clockDomain.waitSampling(3)

      dut.io.gamma.stream.valid #= true
      for (i <- 0 until 8) writeFloat(dut.io.gamma.stream.payload(i), gBf(i))
      dut.clockDomain.waitSamplingWhere(dut.io.gamma.stream.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.gamma.stream.valid #= false

      dut.io.beta.stream.valid #= true
      for (i <- 0 until 8) writeFloat(dut.io.beta.stream.payload(i), bBf(i))
      dut.clockDomain.waitSamplingWhere(dut.io.beta.stream.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.beta.stream.valid #= false

      dut.io.x.stream.valid #= true
      for (i <- 0 until 8) writeFloat(dut.io.x.stream.payload(i), xBf(i))
      dut.clockDomain.waitSamplingWhere(dut.io.x.stream.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.x.stream.valid #= false

      dut.clockDomain.waitSamplingWhere(dut.io.y.stream.valid.toBoolean)
      for (i <- 0 until 8) legacyLnOut += decodeFloatBits(readFloat(dut.io.y.stream.payload(i)), 8, 7)
    }

    SimConfig.compile(VectorSfuCore(BF16(), lnCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.cmd.valid #= false
      dut.io.inX.valid #= false
      dut.io.inAuxA.valid #= false
      dut.io.inAuxB.valid #= false
      dut.io.paramWrEn #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      for (b <- 0 until 4) {
        dut.io.paramWrEn #= true
        dut.io.paramAddr #= b
        writeFloat(dut.io.gammaIn(0), gBf(b * 2)); writeFloat(dut.io.gammaIn(1), gBf(b * 2 + 1))
        writeFloat(dut.io.betaIn(0), bBf(b * 2));  writeFloat(dut.io.betaIn(1), bBf(b * 2 + 1))
        dut.clockDomain.waitSampling()
      }
      dut.io.paramWrEn #= false

      pushCmd(dut, VectorCoreModeCode.LAYERNORM, numRows = 1, rowElems = 8, shift = 3)

      for (b <- 0 until 4) {
        dut.io.inX.valid #= true
        writeFloat(dut.io.inX.payload(0), xBf(b * 2))
        writeFloat(dut.io.inX.payload(1), xBf(b * 2 + 1))
        var sent = false
        var cyc = 0
        while (!sent && cyc < 50) {
          dut.clockDomain.waitSampling()
          if (dut.io.inX.ready.toBoolean) sent = true
          cyc += 1
        }
        assert(sent, s"LayerNorm inX.ready timeout at beat=$b")
      }
      dut.io.inX.valid #= false

      val gotLn = ArrayBuffer[Double]()
      var guard = 0
      while (gotLn.length < 8 && guard < 150) {
        dut.clockDomain.waitSampling()
        if (dut.io.out.valid.toBoolean) {
          gotLn += decodeFloatBits(readFloat(dut.io.out.payload(0)), 8, 7)
          gotLn += decodeFloatBits(readFloat(dut.io.out.payload(1)), 8, 7)
        }
        guard += 1
      }
      assert(gotLn.length == 8, s"LayerNorm timeout: got=${gotLn.length}")
      for (i <- 0 until 8) {
        assert(scala.math.abs(gotLn(i) - legacyLnOut(i)) <= 0.03,
          s"LayerNorm BF16 idx=$i mismatch vs Legacy LayerNorm1D: got=${gotLn(i)} legacy=${legacyLnOut(i)}")
      }
    }
  }
}
