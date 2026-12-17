// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.amba4.axi._
import spinalML.RoundingMode
import spinalML.dtypes.{BF16, I4, I8, I32}
import spinalML.examples.Mnistw4a8Weights
import spinalML.nn._
import spinalML.utils.MathLUTs

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/** Lightweight behavioral AXI4 slave RAM driver for Verilator full-system tests. */
object SimAxiRam {
  def attach(axi: Axi4, cd: ClockDomain, mem: Array[Byte], dataWidth: Int): Unit = {
    val beatBytes = dataWidth / 8
    axi.ar.ready #= false
    axi.r.valid  #= false
    axi.r.last   #= false
    axi.r.id     #= 0
    axi.r.resp   #= 0
    axi.r.data   #= 0
    axi.aw.ready #= false
    axi.w.ready  #= false
    axi.b.valid  #= false
    axi.b.id     #= 0
    axi.b.resp   #= 0

    // Read channel responder (driven/sampled on falling edges for zero posedge race)
    fork {
      while (true) {
        axi.ar.ready #= true
        while (!axi.ar.valid.toBoolean) {
          cd.waitFallingEdge()
        }
        var addr = axi.ar.addr.toLong.toInt
        val len  = axi.ar.len.toInt + 1
        cd.waitFallingEdge()
        axi.ar.ready #= false
        for (b <- 0 until len) {
          var v = BigInt(0)
          for (i <- 0 until beatBytes) {
            val byteVal = if (addr >= 0 && addr + i < mem.length) (mem(addr + i) & 0xFF) else 0
            v |= (BigInt(byteVal) << (i * 8))
          }
          axi.r.valid #= true
          axi.r.data  #= v
          axi.r.last  #= (b == len - 1)
          while (!axi.r.ready.toBoolean) {
            cd.waitFallingEdge()
          }
          cd.waitFallingEdge()
          addr += beatBytes
        }
        axi.r.valid #= false
        axi.r.last  #= false
      }
    }

    // Write channel responder
    fork {
      while (true) {
        axi.aw.ready #= true
        while (!axi.aw.valid.toBoolean) {
          cd.waitFallingEdge()
        }
        var addr = axi.aw.addr.toLong.toInt
        val len  = axi.aw.len.toInt + 1
        cd.waitFallingEdge()
        axi.aw.ready #= false
        axi.w.ready  #= true
        for (b <- 0 until len) {
          while (!axi.w.valid.toBoolean) {
            cd.waitFallingEdge()
          }
          val d = axi.w.data.toBigInt
          val strb = axi.w.strb.toInt
          for (i <- 0 until beatBytes) {
            if (((strb >> i) & 1) != 0 && addr >= 0 && (addr + i) < mem.length) {
              mem(addr + i) = ((d >> (i * 8)) & 0xFF).toByte
            }
          }
          cd.waitFallingEdge()
          addr += beatBytes
        }
        axi.w.ready #= false
        axi.b.valid #= true
        while (!axi.b.ready.toBoolean) {
          cd.waitFallingEdge()
        }
        cd.waitFallingEdge()
        axi.b.valid #= false
      }
    }
  }
}

class Phase4EngineTest extends AnyFunSuite {

  private def refRneShift(x: Long, shift: Int): Long = {
    if (shift <= 0) return x
    if (shift >= 64) return 0L
    val floorDiv = x >> shift
    val rem = x - (floorDiv << shift)
    val half = 1L << (shift - 1)
    if (rem > half) floorDiv + 1
    else if (rem == half && (floorDiv & 1L) != 0L) floorDiv + 1
    else floorDiv
  }

  private def clampI8(x: Long): Int =
    scala.math.max(-128L, scala.math.min(127L, x)).toInt

  private def signExtend4(v: Int): Int = {
    val n = v & 0xF
    if ((n & 0x8) != 0) n - 16 else n
  }

  private def quantizeBf16(v: Double): Double = {
    val enc = MathLUTs.floatEncodeFn(8, 7, RoundingMode.Rne)(v).toInt
    MathLUTs.floatValFn(8, 7)(enc)
  }

  test("MNIST W4A8 topology (28x28x1 Conv 5x5 -> ReLU -> MaxPool 2x2 -> Flatten -> Linear 288->10) bit-exact on GemmFoldedEngine") {
    val rng = new Random(0x2026)
    val engCfg = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = 4,
      macK = 4,
      vecLanes = 2,
      tileMax = (32, 32, 32), // forces 18 M-tiles on 24x24 Conv output + CompactFlatten + 9 K-tiles on Linear 288->10!
      onChipSramBudgetBytes = 32768
    )

    val modelSpec: Seq[LayerSpec] = Seq(
      Conv2D(1, 2, kernelSize = 5, customWeightType = Some(I4())),
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2),
      Flatten(),
      Linear(288, 10, customWeightType = Some(I4()))
    )

    // Real Conv2D kernels from Mnistw4a8Weights + deterministic I4 weights for Linear 288->10
    val convW = Mnistw4a8Weights.convWq.flatten
    val convB = Mnistw4a8Weights.convBq
    val fcW   = Seq.fill(10 * 288)(signExtend4(rng.nextInt(16)))
    val fcB   = Seq.fill(10)(rng.nextInt(41) - 20)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = convW, biasesInt = convB, scaleMuls = Seq(160, 180), shift = 9, isW4 = true),
      4 -> FoldedLayerParams(weightsInt = fcW,   biasesInt = fcB,   scaleMuls = Seq.fill(10)(140), shift = 10, isW4 = true)
    )

    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val plan   = FoldedPlanner.plan(I8(), Seq(28, 28, 1), modelSpec, paramsMap, engCfg, axiCfg.dataWidth)
    val blob   = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val ddrMem = new Array[Byte](256 * 1024)
    val weightBase = 0x10000
    val inputBase  = 0x00000
    val outputBase = 0x30000
    System.arraycopy(blob, 0, ddrMem, weightBase, blob.length)

    // Generate 28x28x1 synthetic MNIST digit image in I8 [-60..60]
    val img = Array.fill(28, 28)(rng.nextInt(121) - 60)
    // Pack input words into DDR (`macK=4` elements/word -> 1 word/pixel `[p0, 0, 0, 0]`)
    for (y <- 0 until 28; x <- 0 until 28) {
      val wIdx = y * 28 + x
      ddrMem(inputBase + wIdx * 4) = (img(y)(x) & 0xFF).toByte
    }

    // Software golden model
    val convOut = Array.ofDim[Int](24, 24, 2)
    val mulsC = Seq(160L, 180L)
    for (yo <- 0 until 24; xo <- 0 until 24; oc <- 0 until 2) {
      var acc = 0L
      for (ky <- 0 until 5; kx <- 0 until 5) {
        acc += img(yo + ky)(xo + kx).toLong * convW(oc * 25 + ky * 5 + kx).toLong
      }
      var q = refRneShift((acc + convB(oc)) * mulsC(oc), 9)
      if (q < 0) q = 0
      convOut(yo)(xo)(oc) = clampI8(q)
    }

    val poolOut = Array.ofDim[Int](12, 12, 2)
    for (yo <- 0 until 12; xo <- 0 until 12; c <- 0 until 2) {
      poolOut(yo)(xo)(c) = Seq(
        convOut(yo * 2)(xo * 2)(c),
        convOut(yo * 2)(xo * 2 + 1)(c),
        convOut(yo * 2 + 1)(xo * 2)(c),
        convOut(yo * 2 + 1)(xo * 2 + 1)(c)
      ).max
    }

    val flat = for (y <- 0 until 12; x <- 0 until 12; c <- 0 until 2) yield poolOut(y)(x)(c)
    val expLogits = for (oc <- 0 until 10) yield {
      var acc = 0L
      for (k <- 0 until 288) acc += flat(k).toLong * fcW(oc * 288 + k).toLong
      clampI8(refRneShift((acc + fcB(oc)) * 140L, 10))
    }

    SimConfig.compile(GemmFoldedEngine(I8(), I32(), plan, axiCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimAxiRam.attach(dut.io.axiMaster, dut.clockDomain, ddrMem, axiCfg.dataWidth)

      dut.io.start #= false
      dut.io.inputDdrAddr #= inputBase
      dut.io.weightDdrAddr #= weightBase
      dut.io.outputDdrAddr #= outputBase
      dut.io.writeToDdr #= true
      dut.io.loadFromDdr #= true
      dut.io.inStream.valid #= false
      dut.io.outStream.ready #= true
      dut.clockDomain.waitSampling(5)

      dut.io.start #= true
      dut.clockDomain.waitSampling()
      dut.io.start #= false

      var cyc = 0
      var done = false
      while (!done && cyc < 50000) {
        dut.clockDomain.waitSampling()
        if (dut.io.done.toBoolean) done = true
        cyc += 1
      }
      assert(done, s"MNIST W4A8 timed out after $cyc cycles")

      for (oc <- 0 until 10) {
        val gotByte = ddrMem(outputBase + oc).toInt // signed Byte -> Int sign-extended cleanly!
        assert(gotByte == expLogits(oc), s"MNIST logit[$oc] mismatch: got=$gotByte exp=${expLogits(oc)}")
      }
    }
  }

  test("Deep multi-layer CNN (Conv2D -> MaxPool2D -> Conv2D -> AvgPool2D -> Linear -> Linear) with multi-tile M/N/K on 128-bit AXI") {
    val rng = new Random(0xBEEF)
    val engCfg = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = 4,
      macK = 4,
      vecLanes = 2,
      tileMax = (8, 8, 12), // small tiles to force M, N, and K tiling + Ping-Pong SRAM_W!
      onChipSramBudgetBytes = 32768
    )

    val modelSpec: Seq[LayerSpec] = Seq(
      Conv2D(3, 6, kernelSize = 3, customWeightType = Some(I4())),   // 8x8 -> 6x6x6 (M=36 -> 5 M-tiles, K_chunks=9)
      ReLU(),
      MaxPool2D(poolSize = 2, stride = 2),                          // 3x3x6
      Conv2D(6, 10, kernelSize = 2, customWeightType = Some(I4())), // 2x2x10 (N=10 -> 2 N-tiles, K_chunks=8)
      ReLU(),
      AvgPool2D(poolSize = 2, stride = 2),                          // 1x1x10
      Flatten(),                                                    // 1x10
      Linear(10, 12, customWeightType = Some(I4())),                // K=10 -> N=12 (2 N-tiles)
      ReLU(),
      Linear(12, 5, customWeightType = Some(I4()))                  // N=5
    )

    val w0 = Seq.fill(6 * 3 * 3 * 3)(signExtend4(rng.nextInt(16)))
    val b0 = Seq.fill(6)(rng.nextInt(25) - 12)
    val w3 = Seq.fill(10 * 2 * 2 * 6)(signExtend4(rng.nextInt(16)))
    val b3 = Seq.fill(10)(rng.nextInt(25) - 12)
    val w7 = Seq.fill(12 * 10)(signExtend4(rng.nextInt(16)))
    val b7 = Seq.fill(12)(rng.nextInt(21) - 10)
    val w9 = Seq.fill(5 * 12)(signExtend4(rng.nextInt(16)))
    val b9 = Seq.fill(5)(rng.nextInt(21) - 10)

    val paramsMap = Map(
      0 -> FoldedLayerParams(weightsInt = w0, biasesInt = b0, scaleMuls = Seq.fill(6)(140), shift = 8, isW4 = true),
      3 -> FoldedLayerParams(weightsInt = w3, biasesInt = b3, scaleMuls = Seq.fill(10)(120), shift = 8, isW4 = true),
      7 -> FoldedLayerParams(weightsInt = w7, biasesInt = b7, scaleMuls = Seq.fill(12)(150), shift = 8, isW4 = true),
      9 -> FoldedLayerParams(weightsInt = w9, biasesInt = b9, scaleMuls = Seq.fill(5)(130), shift = 8, isW4 = true)
    )

    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val plan   = FoldedPlanner.plan(I8(), Seq(8, 8, 3), modelSpec, paramsMap, engCfg, axiCfg.dataWidth)
    val blob   = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val ddrMem = new Array[Byte](256 * 1024)
    val weightBase = 0x10000
    System.arraycopy(blob, 0, ddrMem, weightBase, blob.length)

    val img = Array.fill(8, 8, 3)(rng.nextInt(41) - 20)

    // Golden reference
    val l0 = Array.ofDim[Int](6, 6, 6)
    for (yo <- 0 until 6; xo <- 0 until 6; oc <- 0 until 6) {
      var acc = 0L
      for (ky <- 0 until 3; kx <- 0 until 3; ic <- 0 until 3) {
        acc += img(yo + ky)(xo + kx)(ic).toLong * w0(oc * 27 + (ky * 3 + kx) * 3 + ic).toLong
      }
      var q = refRneShift((acc + b0(oc)) * 140L, 8); if (q < 0) q = 0
      l0(yo)(xo)(oc) = clampI8(q)
    }
    val l2 = Array.ofDim[Int](3, 3, 6)
    for (yo <- 0 until 3; xo <- 0 until 3; c <- 0 until 6) {
      l2(yo)(xo)(c) = Seq(l0(yo*2)(xo*2)(c), l0(yo*2)(xo*2+1)(c), l0(yo*2+1)(xo*2)(c), l0(yo*2+1)(xo*2+1)(c)).max
    }
    val l3 = Array.ofDim[Int](2, 2, 10)
    for (yo <- 0 until 2; xo <- 0 until 2; oc <- 0 until 10) {
      var acc = 0L
      for (ky <- 0 until 2; kx <- 0 until 2; ic <- 0 until 6) {
        acc += l2(yo + ky)(xo + kx)(ic).toLong * w3(oc * 24 + (ky * 2 + kx) * 6 + ic).toLong
      }
      var q = refRneShift((acc + b3(oc)) * 120L, 8); if (q < 0) q = 0
      l3(yo)(xo)(oc) = clampI8(q)
    }
    val l5 = for (c <- 0 until 10) yield {
      val sum = (l3(0)(0)(c) + l3(0)(1)(c) + l3(1)(0)(c) + l3(1)(1)(c)).toLong
      clampI8(refRneShift(sum, 2))
    }
    val l7 = for (oc <- 0 until 12) yield {
      var acc = 0L
      for (k <- 0 until 10) acc += l5(k).toLong * w7(oc * 10 + k).toLong
      var q = refRneShift((acc + b7(oc)) * 150L, 8); if (q < 0) q = 0
      clampI8(q)
    }
    val expFinal = for (oc <- 0 until 5) yield {
      var acc = 0L
      for (k <- 0 until 12) acc += l7(k).toLong * w9(oc * 12 + k).toLong
      clampI8(refRneShift((acc + b9(oc)) * 130L, 8))
    }

    SimConfig.compile(GemmFoldedEngine(I8(), I32(), plan, axiCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimAxiRam.attach(dut.io.axiMaster, dut.clockDomain, ddrMem, axiCfg.dataWidth)

      dut.io.start #= false
      dut.io.weightDdrAddr #= weightBase
      dut.io.outputDdrAddr #= 0x30000
      dut.io.writeToDdr #= false
      dut.io.loadFromDdr #= false
      dut.io.inStream.valid #= false
      dut.io.outStream.ready #= true
      dut.clockDomain.waitSampling(5)

      dut.io.start #= true
      dut.clockDomain.waitSampling()
      dut.io.start #= false

      // Stream input directly via inStream (`8x8x3`, padded to `macK=4` per pixel)
      dut.clockDomain.waitFallingEdge()
      for (y <- 0 until 8; x <- 0 until 8) {
        dut.io.inStream.valid #= true
        for (k <- 0 until 4) {
          dut.io.inStream.payload(k) #= (if (k < 3) img(y)(x)(k) & 0xFF else 0)
        }
        var waitCyc = 0
        while (!dut.io.inStream.ready.toBoolean && waitCyc < 1000) {
          dut.clockDomain.waitFallingEdge()
          waitCyc += 1
        }
        assert(dut.io.inStream.ready.toBoolean, s"inStream stuck at ($y,$x)")
        dut.clockDomain.waitFallingEdge()
      }
      dut.io.inStream.valid #= false

      val outBytes = ArrayBuffer[Int]()
      var cyc = 0
      var done = false
      while (!done && cyc < 50000) {
        dut.clockDomain.waitFallingEdge()
        if (dut.io.outStream.valid.toBoolean && dut.io.outStream.ready.toBoolean) {
          for (k <- 0 until 4) {
            val raw = dut.io.outStream.payload(k).toInt
            outBytes += ((raw << 24) >> 24)
          }
        }
        if (dut.io.done.toBoolean) done = true
        cyc += 1
      }
      assert(done, s"Deep CNN timed out after $cyc cycles")
      for (oc <- 0 until 5) {
        assert(outBytes(oc) == expFinal(oc), s"Deep CNN out[$oc] mismatch: got=${outBytes(oc)} exp=${expFinal(oc)}")
      }
    }
  }

  test("Transformer MLP / Residual block in BF16 (LayerNorm -> Linear -> ReLU -> Linear -> Residual Add -> Softmax)") {
    val rng = new Random(0xF00D)
    val engCfg = EngineConfig(
      mode = EngineMode.GemmFolded,
      macN = 4,
      macK = 4,
      vecLanes = 2,
      tileMax = (4, 8, 8), // multi-N & multi-K tiling on Linear(8->16) and Linear(16->8)
      onChipSramBudgetBytes = 32768
    )

    // Node 0 = Input (3, 8)
    // Node 1 = LayerNorm(8)
    // Node 2 = Linear(8 -> 16)
    // Node 3 = ReLU
    // Node 4 = Linear(16 -> 8)
    // Node 5 = Add(0, 4)  (residual x + MLP(LN(x)))
    // Node 6 = Softmax
    val modelSpec: Seq[LayerSpec] = Seq(
      LayerNorm1D(features = 8),
      Linear(8, 16),
      ReLU(),
      Linear(16, 8),
      Add(0, 4),
      Softmax()
    )

    val seqLen = 3
    val xIn = Array.fill(seqLen, 8)(quantizeBf16((rng.nextDouble() - 0.5) * 2.0))
    val gamma = Seq.fill(8)(quantizeBf16(0.5 + rng.nextDouble()))
    val beta  = Seq.fill(8)(quantizeBf16((rng.nextDouble() - 0.5) * 0.5))
    val wUp   = Seq.fill(16 * 8)(quantizeBf16((rng.nextDouble() - 0.5) * 0.8))
    val bUp   = Seq.fill(16)(quantizeBf16((rng.nextDouble() - 0.5) * 0.2))
    val wDown = Seq.fill(8 * 16)(quantizeBf16((rng.nextDouble() - 0.5) * 0.8))
    val bDown = Seq.fill(8)(quantizeBf16((rng.nextDouble() - 0.5) * 0.2))

    val paramsMap = Map(
      0 -> FoldedLayerParams(gammaDouble = gamma, betaDouble = beta),
      1 -> FoldedLayerParams(weightsDouble = wUp, biasesDouble = bUp),
      3 -> FoldedLayerParams(weightsDouble = wDown, biasesDouble = bDown)
    )

    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
    val plan   = FoldedPlanner.plan(BF16(), Seq(seqLen, 8), modelSpec, paramsMap, engCfg, axiCfg.dataWidth, accBits = 16)
    val blob   = plan.buildWeightBlob(paramsMap, axiCfg.dataWidth)

    val ddrMem = new Array[Byte](256 * 1024)
    val weightBase = 0x10000
    val inputBase  = 0x00000
    val outputBase = 0x20000
    System.arraycopy(blob, 0, ddrMem, weightBase, blob.length)

    // Write BF16 input tensor into DDR (little-endian 16-bit per BF16 element)
    for (r <- 0 until seqLen; c <- 0 until 8) {
      val enc = MathLUTs.floatEncodeFn(8, 7, RoundingMode.Rne)(xIn(r)(c)).toInt
      val off = inputBase + (r * 8 + c) * 2
      ddrMem(off) = (enc & 0xFF).toByte
      ddrMem(off + 1) = ((enc >> 8) & 0xFF).toByte
    }

    // Float64 golden reference for Transformer block
    val refProb = for (r <- 0 until seqLen) yield {
      val row = xIn(r)
      val mu = row.sum / 8.0
      val varV = row.map(v => (v - mu) * (v - mu)).sum / 8.0
      val invStd = 1.0 / Math.sqrt(varV + 1e-5)
      val ln = (0 until 8).map(c => (row(c) - mu) * invStd * gamma(c) + beta(c))
      val h = (0 until 16).map { oc =>
        val acc = (0 until 8).map(ic => ln(ic) * wUp(oc * 8 + ic)).sum + bUp(oc)
        if (acc < 0.0) 0.0 else acc
      }
      val mlp = (0 until 8).map(oc => (0 until 16).map(ic => h(ic) * wDown(oc * 16 + ic)).sum + bDown(oc))
      val res = (0 until 8).map(c => row(c) + mlp(c))
      val m = res.max
      val exps = res.map(v => Math.exp(v - m))
      val s = exps.sum
      exps.map(_ / s)
    }

    SimConfig.compile(GemmFoldedEngine(BF16(), BF16(), plan, axiCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      SimAxiRam.attach(dut.io.axiMaster, dut.clockDomain, ddrMem, axiCfg.dataWidth)

      dut.io.start #= false
      dut.io.inputDdrAddr #= inputBase
      dut.io.weightDdrAddr #= weightBase
      dut.io.outputDdrAddr #= outputBase
      dut.io.writeToDdr #= true
      dut.io.loadFromDdr #= true
      dut.io.inStream.valid #= false
      dut.io.outStream.ready #= true
      dut.clockDomain.waitSampling(5)

      dut.io.start #= true
      dut.clockDomain.waitSampling()
      dut.io.start #= false

      var cyc = 0
      var done = false
      while (!done && cyc < 50000) {
        dut.clockDomain.waitSampling()
        if (dut.io.done.toBoolean) done = true
        cyc += 1
      }
      assert(done, s"Transformer BF16 block timed out after $cyc cycles")

      for (r <- 0 until seqLen) {
        val gotRow = for (c <- 0 until 8) yield {
          val off = outputBase + (r * 8 + c) * 2
          val bits = (ddrMem(off) & 0xFF) | ((ddrMem(off + 1) & 0xFF) << 8)
          MathLUTs.floatValFn(8, 7)(bits)
        }
        val rowSum = gotRow.sum
        assert(scala.math.abs(rowSum - 1.0) < 0.08, s"Row $r softmax sum=$rowSum (vals=$gotRow)")
        for (c <- 0 until 8) {
          assert(scala.math.abs(gotRow(c) - refProb(r)(c)) < 0.03,
            s"Transformer BF16 row=$r col=$c mismatch: got=${gotRow(c)} ref=${refProb(r)(c)}")
        }
      }
    }
  }
}
