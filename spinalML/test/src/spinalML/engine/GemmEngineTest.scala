// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinalML.dtypes.{FP8_E4M3, FloatML, I8, I32}

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/**
 * Self-contained simulation testbench wrapping [[GemmEngine]] with
 * synchronous 1-cycle BRAMs (`Mem.readSync`) for tile A and tile W.
 */
case class GemmEngineTestHarness[T <: Data, TAcc <: Data](
  dataType: HardType[T],
  accType: HardType[TAcc],
  cfg: GemmEngineConfig
) extends Component {
  val aAddrW = log2Up((cfg.maxTileM * cfg.maxChunksK) max 2)
  val wAddrW = log2Up((cfg.maxNGrps * cfg.maxChunksK) max 2)

  val io = new Bundle {
    val cmd       = slave(Stream(GemmCmd(cfg)))
    val aWrEn     = in(Bool())
    val aWrAddr   = in(UInt(aAddrW bits))
    val aWrData   = in(Vec(dataType, cfg.macK))
    val wWrEn     = in(Bool())
    val wWrAddr   = in(UInt(wAddrW bits))
    val wWrData   = in(Vec(Vec(dataType, cfg.macK), cfg.macN))
    val curChunks = in(UInt(log2Up(cfg.maxChunksK + 1) bits))
    val out       = master(Stream(Vec(accType, cfg.outLanes)))
    val busy      = spinal.core.out(Bool())
    val done      = spinal.core.out(Bool())
  }

  val memA = Mem(Vec(dataType, cfg.macK), cfg.maxTileM * cfg.maxChunksK)
  val memW = Mem(Vec(Vec(dataType, cfg.macK), cfg.macN), cfg.maxNGrps * cfg.maxChunksK)

  when(io.aWrEn) { memA.write(io.aWrAddr, io.aWrData) }
  when(io.wWrEn) { memW.write(io.wWrAddr, io.wWrData) }

  val dut = GemmEngine(dataType, accType, cfg)
  dut.io.cmd <> io.cmd
  io.out     <> dut.io.out
  io.busy    := dut.io.busy
  io.done    := dut.io.done

  val aRdAddr = (dut.io.aPort.row.resize(aAddrW) * io.curChunks.resize(aAddrW) + dut.io.aPort.kChunk.resize(aAddrW)).resize(aAddrW)
  dut.io.aPort.data := memA.readSync(aRdAddr, enable = dut.io.aPort.valid)
  dut.io.wPort.data := memW.readSync(dut.io.wPort.addr, enable = dut.io.wPort.valid)
}

class GemmEngineTest extends AnyFunSuite {

  private def encodeSignedBits(v: Int, width: Int): BigInt = {
    val mask = (BigInt(1) << width) - 1
    BigInt(v) & mask
  }

  private def writeTileSInt(
    dut: GemmEngineTestHarness[SInt, SInt],
    cfg: GemmEngineConfig,
    aMat: Seq[Seq[Int]],
    wMat: Seq[Seq[Int]],
    tailGarbage: Int = 0
  ): Unit = {
    val m = aMat.length
    val k = aMat.head.length
    val n = wMat.head.length
    val chunksK = (k + cfg.macK - 1) / cfg.macK
    val nGrps   = (n + cfg.macN - 1) / cfg.macN

    dut.io.curChunks #= chunksK
    for (r <- 0 until m; kc <- 0 until chunksK) {
      val addr = r * chunksK + kc
      dut.io.aWrEn #= true
      dut.io.aWrAddr #= addr
      for (l <- 0 until cfg.macK) {
        val col = kc * cfg.macK + l
        val v = if (col < k) aMat(r)(col) else tailGarbage
        dut.io.aWrData(l) #= v
      }
      dut.clockDomain.waitSampling()
    }
    dut.io.aWrEn #= false

    for (ng <- 0 until nGrps; kc <- 0 until chunksK) {
      val addr = ng * chunksK + kc
      dut.io.wWrEn #= true
      dut.io.wWrAddr #= addr
      for (c <- 0 until cfg.macN; l <- 0 until cfg.macK) {
        val col = ng * cfg.macN + c
        val row = kc * cfg.macK + l
        val v = if (col < n && row < k) wMat(row)(col) else tailGarbage
        dut.io.wWrData(c)(l) #= v
      }
      dut.clockDomain.waitSampling()
    }
    dut.io.wWrEn #= false
  }

  private def runSIntTile(
    dut: GemmEngineTestHarness[SInt, SInt],
    cfg: GemmEngineConfig,
    m: Int,
    k: Int,
    n: Int,
    seedFromAcc: Boolean,
    emitOut: Boolean,
    stallOutCycles: Int = 0,
    randomBackpressure: Boolean = false
  ): Seq[Int] = {
    val chunksK = (k + cfg.macK - 1) / cfg.macK
    val remK = k % cfg.macK
    val lastMask = if (remK == 0) (1 << cfg.macK) - 1 else (1 << remK) - 1

    val rng = new Random(0xC0FFEE)
    val expectedBeats = if (emitOut) m * ((n + cfg.outLanes - 1) / cfg.outLanes) else 0
    val collected = ArrayBuffer[Int]()

    dut.io.cmd.valid #= true
    dut.io.cmd.payload.curM #= m
    dut.io.cmd.payload.curN #= n
    dut.io.cmd.payload.curChunksK #= chunksK
    dut.io.cmd.payload.curLastMask #= lastMask
    dut.io.cmd.payload.seedFromAcc #= seedFromAcc
    dut.io.cmd.payload.emitOut #= emitOut
    dut.io.out.ready #= (stallOutCycles == 0)

    dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
    dut.clockDomain.waitSampling()
    dut.io.cmd.valid #= false

    var cycles = 0
    var doneSeen = false
    while (!doneSeen && cycles < 5000) {
      val stallNow = cycles < stallOutCycles || (randomBackpressure && rng.nextInt(4) == 0)
      dut.io.out.ready #= !stallNow
      dut.clockDomain.waitSampling()
      if (dut.io.out.valid.toBoolean && dut.io.out.ready.toBoolean) {
        for (l <- 0 until cfg.outLanes) {
          collected += dut.io.out.payload(l).toInt
        }
      }
      if (dut.io.done.toBoolean) {
        doneSeen = true
      }
      cycles += 1
    }
    assert(doneSeen, s"GemmEngine timed out for (M=$m, K=$k, N=$n, seed=$seedFromAcc, emit=$emitOut)")
    if (emitOut) {
      // Truncate padded outLanes on partial last group if outLanes > 1
      val perRowBeats = (n + cfg.outLanes - 1) / cfg.outLanes
      val out = ArrayBuffer[Int]()
      for (r <- 0 until m; b <- 0 until perRowBeats; l <- 0 until cfg.outLanes) {
        val col = b * cfg.outLanes + l
        if (col < n) {
          out += collected((r * perRowBeats + b) * cfg.outLanes + l)
        }
      }
      assert(collected.length == expectedBeats * cfg.outLanes)
      out.toSeq
    } else {
      assert(collected.isEmpty)
      Seq.empty
    }
  }

  private def refMatmul(a: Seq[Seq[Int]], w: Seq[Seq[Int]]): Seq[Int] = {
    val m = a.length
    val k = a.head.length
    val n = w.head.length
    for (r <- 0 until m; c <- 0 until n) yield {
      (0 until k).map(i => a(r)(i) * w(i)(c)).sum
    }
  }

  test("Runtime shapes (non-multiple M, K, N and 1x1x1 edge) on one I8->I32 instance") {
    val cfg = GemmEngineConfig(macN = 4, macK = 4, outLanes = 1, maxTileM = 16, maxTileN = 16, maxTileK = 32)
    SimConfig.compile(GemmEngineTestHarness(I8(), I32(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aWrEn #= false
      dut.io.wWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      val rng = new Random(42)
      val cases = Seq((3, 5, 5), (2, 8, 8), (1, 1, 1), (4, 13, 9))
      for ((m, k, n) <- cases) {
        val a = Seq.fill(m, k)(rng.nextInt(31) - 15)
        val w = Seq.fill(k, n)(rng.nextInt(31) - 15)
        // Put non-zero garbage in unused tail lanes to verify curLastMask & N-bounds
        writeTileSInt(dut, cfg, a, w, tailGarbage = 77)
        val got = runSIntTile(dut, cfg, m, k, n, seedFromAcc = false, emitOut = true)
        val exp = refMatmul(a, w)
        assert(got == exp, s"Mismatch on ($m,$k,$n): got=$got expected=$exp")
      }
    }
  }

  test("macK=1 (treeLat=0) single-pass and multi-K-pass accumulation") {
    val cfg = GemmEngineConfig(macN = 2, macK = 1, outLanes = 1, maxTileM = 8, maxTileN = 8, maxTileK = 8)
    SimConfig.compile(GemmEngineTestHarness(I8(), I32(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aWrEn #= false
      dut.io.wWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      val a = Seq(
        Seq(1, -2, 3, 4, -5),
        Seq(6, 7, -8, 9, 10),
        Seq(-3, 2, 1, -4, 5)
      )
      val w = Seq(
        Seq(2, -1, 3),
        Seq(4, 5, -2),
        Seq(-3, 1, 4),
        Seq(7, -6, 2),
        Seq(1, 2, -3)
      )

      // Pass 0: K[0..1]
      writeTileSInt(dut, cfg, a.map(_.slice(0, 2)), w.slice(0, 2))
      runSIntTile(dut, cfg, m = 3, k = 2, n = 3, seedFromAcc = false, emitOut = false)

      // Pass 1: K[2..3]
      writeTileSInt(dut, cfg, a.map(_.slice(2, 4)), w.slice(2, 4))
      runSIntTile(dut, cfg, m = 3, k = 2, n = 3, seedFromAcc = true, emitOut = false)

      // Pass 2: K[4..4]
      writeTileSInt(dut, cfg, a.map(_.slice(4, 5)), w.slice(4, 5))
      val got = runSIntTile(dut, cfg, m = 3, k = 1, n = 3, seedFromAcc = true, emitOut = true)
      val exp = refMatmul(a, w)
      assert(got == exp, s"macK=1 multi-pass mismatch: got=$got expected=$exp")
    }
  }

  test("Multi-K-pass tiling (seedFromAcc + accMem) for macN=4, macK=4") {
    val cfg = GemmEngineConfig(macN = 4, macK = 4, outLanes = 1, maxTileM = 8, maxTileN = 8, maxTileK = 4)
    SimConfig.compile(GemmEngineTestHarness(I8(), I32(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aWrEn #= false
      dut.io.wWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      val rng = new Random(123)
      val m = 5; val k = 11; val n = 7
      val a = Seq.fill(m, k)(rng.nextInt(25) - 12)
      val w = Seq.fill(k, n)(rng.nextInt(25) - 12)

      val kSplits = Seq((0, 4, false, false), (4, 8, true, false), (8, 11, true, true))
      var got = Seq.empty[Int]
      for ((lo, hi, seed, emit) <- kSplits) {
        writeTileSInt(dut, cfg, a.map(_.slice(lo, hi)), w.slice(lo, hi), tailGarbage = -99)
        got = runSIntTile(dut, cfg, m, hi - lo, n, seedFromAcc = seed, emitOut = emit)
      }
      val exp = refMatmul(a, w)
      assert(got == exp, s"Multi-K-pass mismatch: got=$got expected=$exp")
    }
  }

  test("Backpressure stress (curChunksK=1, macN=4, outLanes=2, heavy out.ready stalls)") {
    val cfg = GemmEngineConfig(macN = 4, macK = 8, outLanes = 2, maxTileM = 8, maxTileN = 8, maxTileK = 16)
    SimConfig.compile(GemmEngineTestHarness(I8(), I32(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aWrEn #= false
      dut.io.wWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.out.ready #= false
      dut.clockDomain.waitSampling(3)

      val rng = new Random(777)
      val m = 6; val k = 3; val n = 7
      val a = Seq.fill(m, k)(rng.nextInt(31) - 15)
      val w = Seq.fill(k, n)(rng.nextInt(31) - 15)
      writeTileSInt(dut, cfg, a, w, tailGarbage = 55)
      val got = runSIntTile(dut, cfg, m, k, n, seedFromAcc = false, emitOut = true,
        stallOutCycles = 25, randomBackpressure = true)
      val exp = refMatmul(a, w)
      assert(got == exp, s"Backpressure mismatch: got=$got expected=$exp")
    }
  }

  test("FP8_E4M3 with NaN tail-lane masking and outLanes=1") {
    val cfg = GemmEngineConfig(macN = 2, macK = 4, outLanes = 1, maxTileM = 4, maxTileN = 4, maxTileK = 8)
    SimConfig.compile(GemmEngineTestHarness(FP8_E4M3(), FP8_E4M3(), cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aWrEn #= false
      dut.io.wWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      // Exact FP8 E4M3 encodings: 1.0 = 0x38, 2.0 = 0x40, -1.0 = 0xB8, 0.5 = 0x30, NaN = 0x7F
      val fpOne  = 0x38
      val fpTwo  = 0x40
      val fpNeg1 = 0xB8
      val fpHalf = 0x30
      val fpNaN  = 0x7F

      // A[2, 3] * W[3, 3] (k=3 leaves lane 3 masked; tail filled with NaN 0x7F)
      val aBits = Seq(
        Seq(fpOne, fpTwo, fpHalf),
        Seq(fpNeg1, fpOne, fpOne)
      )
      val wBits = Seq(
        Seq(fpOne, fpTwo, fpHalf),
        Seq(fpHalf, fpOne, fpNeg1),
        Seq(fpTwo, fpHalf, fpOne)
      )
      // Row 0 dot cols:
      // col 0: 1*1 + 2*0.5 + 0.5*2 = 1 + 1 + 1 = 3.0 -> 0x44
      // col 1: 1*2 + 2*1 + 0.5*0.5 = 2 + 2 + 0.25 = 4.25 -> (FP8 E4M3: 4.0=0x48, 4.5=0x49; in tree: (2+2)+0.25 -> 4.0 + 0.25 = 4.25 -> 0x48 or 0x49)
      // Row 1 dot cols:
      // col 0: -1*1 + 1*0.5 + 1*2 = (-1 + 0.5) + 2 = -0.5 + 2 = 1.5 -> 0x3C
      // col 1: -1*2 + 1*1 + 1*0.5 = (-2 + 1) + 0.5 = -1 + 0.5 = -0.5 -> 0xB0
      // col 2: -1*0.5 + 1*(-1) + 1*1 = (-0.5 + -1) + 1 = -1.5 + 1 = -0.5 -> 0xB0

      def writeFp8(f: FloatML, bits: Int): Unit = {
        f.sign #= ((bits >> 7) & 1) != 0
        f.exponent #= (bits >> 3) & 0xF
        f.mantissa #= bits & 0x7
      }
      def readFp8(f: FloatML): Int = {
        val s = if (f.sign.toBoolean) 1 else 0
        (s << 7) | (f.exponent.toInt << 3) | f.mantissa.toInt
      }

      dut.io.curChunks #= 1
      for (r <- 0 until 2) {
        dut.io.aWrEn #= true
        dut.io.aWrAddr #= r
        for (l <- 0 until cfg.macK) {
          val bits = if (l < 3) aBits(r)(l) else fpNaN
          writeFp8(dut.io.aWrData(l), bits)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.aWrEn #= false

      for (ng <- 0 until 2) {
        dut.io.wWrEn #= true
        dut.io.wWrAddr #= ng
        for (c <- 0 until cfg.macN; l <- 0 until cfg.macK) {
          val col = ng * cfg.macN + c
          val bits = if (col < 3 && l < 3) wBits(l)(col) else fpNaN
          writeFp8(dut.io.wWrData(c)(l), bits)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.wWrEn #= false

      dut.io.cmd.valid #= true
      dut.io.cmd.payload.curM #= 2
      dut.io.cmd.payload.curN #= 3
      dut.io.cmd.payload.curChunksK #= 1
      dut.io.cmd.payload.curLastMask #= 0x7 // lanes 0..2 valid, lane 3 NaN masked!
      dut.io.cmd.payload.seedFromAcc #= false
      dut.io.cmd.payload.emitOut #= true
      dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.cmd.valid #= false

      val outBits = ArrayBuffer[Int]()
      var cyc = 0
      var done = false
      while (!done && cyc < 1000) {
        dut.clockDomain.waitSampling()
        if (dut.io.out.valid.toBoolean && dut.io.out.ready.toBoolean) {
          outBits += readFp8(dut.io.out.payload(0))
        }
        if (dut.io.done.toBoolean) done = true
        cyc += 1
      }
      assert(done)
      assert(outBits.length == 6)
      // Verify no NaN leaked from masked lane 3 (0x7F / 0xFF)
      assert(outBits.forall(b => (b & 0x7F) != 0x7F), s"NaN leaked from tail lane: ${outBits.map(_.toHexString)}")
      assert(outBits(0) == 0x44, f"c00 expected 3.0 (0x44), got 0x${outBits(0)}%02x")
      assert(outBits(3) == 0x3C, f"c10 expected 1.5 (0x3C), got 0x${outBits(3)}%02x")
      assert(outBits(4) == 0xB0, f"c11 expected -0.5 (0xB0), got 0x${outBits(4)}%02x")
      assert(outBits(5) == 0xB0, f"c12 expected -0.5 (0xB0), got 0x${outBits(5)}%02x")
    }
  }
}
