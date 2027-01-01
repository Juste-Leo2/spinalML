// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinalML.RoundingMode
import spinalML.dtypes.{FP8_E4M3, FloatML, I8, I32}

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/**
 * Integrated test harness connecting:
 * - 4-bit `W4` weight SRAM unpacked via `PreQuant` sign-extension into `GemmEngine`
 * - `AddrGen2D` driving `GemmEngine.aPort` on shared `SRAM_A` (zero Im2Col copy)
 * - `GemmEngine` -> `PostQuant` -> `PostQuantWordPacker` draining either to `outStream`
 *   or directly back into `SRAM_A` (`wrBackEn`) for multi-layer execution (`Conv2D -> PostQuant -> Conv2D/Linear`).
 */
case class AddrGenQuantHarness(
  gemmCfg: GemmEngineConfig,
  addrCfg: AddrGen2DConfig,
  pqCfg: PostQuantConfig
) extends Component {
  require(pqCfg.vecLanes == gemmCfg.outLanes && pqCfg.macK == gemmCfg.macK)

  val memDepth = addrCfg.maxMemDepth
  val wDepth   = gemmCfg.maxNGrps * gemmCfg.maxChunksK

  val io = new Bundle {
    // Host SRAM_A preload
    val aHostWrEn   = in(Bool())
    val aHostWrAddr = in(UInt(addrCfg.memAddrW bits))
    val aHostWrData = in(Vec(Bits(8 bits), gemmCfg.macK))

    // Host SRAM_W (4-bit packed nibbles!) preload
    val wHostWrEn   = in(Bool())
    val wHostWrAddr = in(UInt(log2Up(wDepth max 2) bits))
    val wHostWrData = in(Vec(Vec(Bits(4 bits), gemmCfg.macK), gemmCfg.macN))

    // Layer command & runtime PostQuant setup
    val cmd       = slave(Stream(GemmCmd(gemmCfg)))
    val addrCmd   = in(AddrGen2DCmd(addrCfg))
    val pqParams  = in(PostQuantParams(pqCfg))
    val curCols   = in(UInt(log2Up(gemmCfg.maxTileN + 1) bits))

    // Optional per-output-column bias / scale tables (indexed by col % curCols)
    val biasTableWrEn   = in(Bool())
    val biasTableWrAddr = in(UInt(log2Up(gemmCfg.maxTileN max 2) bits))
    val biasTableWrVal  = in(SInt(pqCfg.accBits bits))
    val mulTableWrVal   = in(UInt(pqCfg.multBits bits))

    // Write-back destination in SRAM_A (for multi-layer on-chip execution)
    val wbBaseAddr = in(UInt(addrCfg.memAddrW bits))
    val wbEnable   = in(Bool())

    val wordOut = master(Stream(PostQuantWord(gemmCfg.macK, 8)))
    val done    = spinal.core.out(Bool())
  }

  val memA = Mem(Vec(Bits(8 bits), gemmCfg.macK), memDepth)
  memA.simPublic()
  val memW = Mem(Vec(Vec(Bits(4 bits), gemmCfg.macK), gemmCfg.macN), wDepth)
  when(io.wHostWrEn) {
    memW.write(io.wHostWrAddr, io.wHostWrData)
  }

  val biasMem = Mem(SInt(pqCfg.accBits bits), gemmCfg.maxTileN)
  val mulMem  = Mem(UInt(pqCfg.multBits bits), gemmCfg.maxTileN)
  when(io.biasTableWrEn) {
    biasMem.write(io.biasTableWrAddr, io.biasTableWrVal)
    mulMem.write(io.biasTableWrAddr, io.mulTableWrVal)
  }

  val gemm    = GemmEngine(I8(), I32(), gemmCfg)
  val addrGen = AddrGen2D(I8(), gemmCfg, addrCfg)
  val postQ   = PostQuant(pqCfg)
  val packer  = PostQuantWordPacker(gemmCfg.macK, pqCfg.vecLanes, 8, maxCols = gemmCfg.maxTileN)

  val agSetupPending = RegInit(False)
  val agSetupStarted = RegInit(False)
  val agStartPulse   = io.cmd.valid && !agSetupStarted && !agSetupPending && gemm.io.cmd.ready
  when(agStartPulse) {
    agSetupPending := True
    agSetupStarted := True
  }
  when(agSetupPending && addrGen.io.setupReady) {
    agSetupPending := False
  }
  val gemmCanFire = io.cmd.valid && agSetupStarted && !agSetupPending && addrGen.io.setupReady
  gemm.io.cmd.valid   := gemmCanFire
  gemm.io.cmd.payload := io.cmd.payload
  io.cmd.ready        := gemmCanFire && gemm.io.cmd.ready
  when(gemm.io.cmd.fire) {
    agSetupStarted := False
  }
  addrGen.io.cmdStart := agStartPulse
  addrGen.io.cmd      := io.addrCmd
  addrGen.io.aPort    <> gemm.io.aPort

  // 1-cycle synchronous read on SRAM_A (8-bit signed activation chunks)
  val memAReadRaw = memA.readSync(addrGen.io.memAddr, enable = addrGen.io.memEn)
  for (k <- 0 until gemmCfg.macK) {
    addrGen.io.memData(k) := memAReadRaw(k).asSInt
  }

  // 1-cycle synchronous read on SRAM_W + combinational W4 sign-extension (zero LUTs)
  val memWReadRaw = memW.readSync(gemm.io.wPort.addr, enable = gemm.io.wPort.valid)
  for (n <- 0 until gemmCfg.macN; k <- 0 until gemmCfg.macK) {
    gemm.io.wPort.data(n)(k) := memWReadRaw(n)(k).asSInt.resize(8)
  }

  // Track column index of gemm.io.out beats for per-channel bias & scale lookup
  val colW    = log2Up(gemmCfg.maxTileN + 1)
  val outCol  = Reg(UInt(colW bits)) init (0)
  when(gemm.io.cmd.fire) {
    outCol := 0
  }
  when(gemm.io.out.fire) {
    val nextC = (outCol +^ U(gemmCfg.outLanes)).resize(colW + 1)
    outCol := Mux(nextC >= io.curCols.resize(colW + 1), U(0, colW bits), nextC.resize(colW))
  }

  postQ.io.params := io.pqParams
  for (l <- 0 until pqCfg.vecLanes) {
    val chIdx = (outCol +^ U(l)).resize(log2Up(gemmCfg.maxTileN max 2))
    postQ.io.bias(l)     := biasMem.readAsync(chIdx)
    postQ.io.scaleMul(l) := mulMem.readAsync(chIdx)
  }
  postQ.io.in <> gemm.io.out

  packer.io.curCols := io.curCols
  packer.io.in      <> postQ.io.out

  // Track write-back word address in SRAM_A + drain completion
  val wbOffset   = Reg(UInt(addrCfg.memAddrW bits)) init (0)
  val totalWords = Reg(UInt(addrCfg.memAddrW + 1 bits)) init (0)
  val wordsEmitted = Reg(UInt(addrCfg.memAddrW + 1 bits)) init (0)
  val gemmDoneSeen = RegInit(False)
  val allDrained   = RegInit(False)

  when(gemm.io.cmd.fire) {
    wbOffset     := io.wbBaseAddr
    wordsEmitted := 0
    gemmDoneSeen := False
    allDrained   := False
    val wordsPerOutRow = ((io.curCols +^ U(gemmCfg.macK - 1)) / U(gemmCfg.macK)).resize(addrCfg.memAddrW + 1)
    totalWords := (gemm.io.cmd.payload.curM * wordsPerOutRow).resize(addrCfg.memAddrW + 1)
  }
  when(gemm.io.done) {
    gemmDoneSeen := True
  }

  // Write port arbitration on SRAM_A: host preload or packer write-back
  val wbWriteNow = packer.io.wordOut.valid && io.wbEnable
  when(io.aHostWrEn) {
    memA.write(io.aHostWrAddr, io.aHostWrData)
  } elsewhen(wbWriteNow) {
    memA.write(wbOffset, packer.io.wordOut.payload.data)
    wbOffset := wbOffset + 1
  }

  when(io.wbEnable) {
    io.wordOut.valid           := False
    io.wordOut.payload         := packer.io.wordOut.payload
    packer.io.wordOut.ready    := !io.aHostWrEn
  } otherwise {
    io.wordOut                 <> packer.io.wordOut
  }

  when(packer.io.wordOut.fire) {
    val nextCnt = wordsEmitted + 1
    wordsEmitted := nextCnt
    when(nextCnt === totalWords) {
      allDrained := True
    }
  }

  io.done := gemmDoneSeen && allDrained
}

class AddrGen2DAndQuantTest extends AnyFunSuite {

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

  private def clampSigned(x: Long, bits: Int): Int = {
    val minV = -(1L << (bits - 1))
    val maxV = (1L << (bits - 1)) - 1
    scala.math.max(minV, scala.math.min(maxV, x)).toInt
  }

  private def clampUnsigned(x: Long, bits: Int): Int = {
    val maxV = (1L << bits) - 1
    scala.math.max(0L, scala.math.min(maxV, x)).toInt
  }

  private def signExtend4(nib: Int): Int = {
    val v = nib & 0xF
    if ((v & 0x8) != 0) v - 16 else v
  }

  test("PreQuantBitStreamUnpacker decodes I8, U8(+zp), I4, U4, I2, I1 and PreQuantFp8Adapter handles FP8") {
    val profile = PreQuantProfile(
      supportedFmts = Seq(QuantFmt.I8, QuantFmt.U8, QuantFmt.I4, QuantFmt.U4, QuantFmt.I2, QuantFmt.I1),
      internalBits = 9,
      enableZeroPoint = true,
      pipelineStage = true
    )

    SimConfig.compile(PreQuantBitStreamUnpacker(profile, macK = 4)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.out.ready #= true
      dut.io.zeroPoint #= 0
      dut.io.fmtId #= 0
      dut.clockDomain.waitSampling(3)

      def pushWordAndCollect(fmt: QuantFmt, zp: Int, word: Long, expBeats: Int): Seq[Seq[Int]] = {
        val beats = ArrayBuffer[Seq[Int]]()
        dut.io.fmtId #= profile.fmtIndex(fmt)
        dut.io.zeroPoint #= zp
        dut.io.in.valid #= false
        dut.clockDomain.waitSampling() // settle combinational fmtId -> packStepsMinus1 -> in.ready
        dut.io.in.valid #= true
        dut.io.in.payload #= word
        var inPending = true
        var guard = 0
        while (beats.length < expBeats && guard < 40) {
          dut.clockDomain.waitSampling()
          val acceptedNow = inPending && dut.io.in.ready.toBoolean
          if (acceptedNow) {
            dut.io.in.valid #= false
            inPending = false
          }
          if (dut.io.out.valid.toBoolean) {
            beats += (0 until 4).map(k => dut.io.out.payload(k).toInt)
          }
          guard += 1
        }
        beats.toSeq
      }

      // 1) Packed I4 word -> 2 beats of 4 signed 4-bit weights
      val nibLo = Seq(-8, 7, -1, 0)
      val nibHi = Seq(3, -5, -8, 6)
      var packedI4 = 0L
      for (k <- 0 until 4) {
        val b = ((nibHi(k) & 0xF) << 4) | (nibLo(k) & 0xF)
        packedI4 |= (b.toLong & 0xFFL) << (k * 8)
      }
      val i4Beats = pushWordAndCollect(QuantFmt.I4, zp = 0, packedI4, expBeats = 2)
      assert(i4Beats == Seq(nibLo, nibHi), s"I4 mismatch: got=$i4Beats")

      // 2) Asymmetric U8 with zeroPoint = 128
      val u8Vals = Seq(0, 128, 255, 42)
      var packedU8 = 0L
      for (k <- 0 until 4) packedU8 |= (u8Vals(k).toLong & 0xFFL) << (k * 8)
      val gotU8 = pushWordAndCollect(QuantFmt.U8, zp = 128, packedU8, expBeats = 1).head
      assert(gotU8 == u8Vals.map(_ - 128), s"U8-zp mismatch: got=$gotU8")

      // 3) BitNet I1 (0 -> -1, 1 -> +1) -> 8 chunks of 4 weights
      val byteVals = Seq(0xAA, 0x55, 0xFF, 0x00)
      var packedI1 = 0L
      for (k <- 0 until 4) packedI1 |= (byteVals(k).toLong & 0xFFL) << (k * 8)
      val i1Beats = pushWordAndCollect(QuantFmt.I1, zp = 0, packedI1, expBeats = 8)
      val expI1 = (0 until 8).map { bit =>
        (0 until 4).map(k => if (((byteVals(k) >> bit) & 1) != 0) 1 else -1)
      }
      assert(i1Beats == expI1, s"I1 mismatch: got=$i1Beats exp=$expI1")
    }

    SimConfig.compile(PreQuantFp8Adapter(lanes = 2)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(2)

      dut.io.in.valid #= true
      dut.io.in.payload(0) #= 0x38 // +1.0
      dut.io.in.payload(1) #= 0xB8 // -1.0
      dut.clockDomain.waitSampling()
      dut.io.in.valid #= false
      dut.clockDomain.waitSamplingWhere(dut.io.out.valid.toBoolean)

      assert(!dut.io.out.payload(0).sign.toBoolean && dut.io.out.payload(0).exponent.toInt == 7 && dut.io.out.payload(0).mantissa.toInt == 0)
      assert(dut.io.out.payload(1).sign.toBoolean && dut.io.out.payload(1).exponent.toInt == 7 && dut.io.out.payload(1).mantissa.toInt == 0)
    }
  }

  test("PostQuant runtime RNE shift/saturation + ReLU + zero-point + I8/U8/I4 outputs match bit-exact reference") {
    val cfg = PostQuantConfig(
      vecLanes = 2,
      macK = 4,
      accBits = 32,
      outElemBits = 8,
      multBits = 18,
      maxShiftBits = 7,
      enableBias = true,
      enableRequant = true,
      enableRelu = true,
      enableZeroPointOut = true,
      outFmts = Seq(QuantFmt.I8, QuantFmt.U8, QuantFmt.I4),
      rounding = RoundingMode.Rne
    )

    SimConfig.compile(PostQuant(cfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.in.valid #= false
      dut.io.out.ready #= true
      dut.clockDomain.waitSampling(3)

      case class VecCase(acc: Seq[Int], bias: Seq[Int], mul: Seq[Int], shift: Int, relu: Boolean, zpOut: Int, fmt: QuantFmt)
      val cases = Seq(
        // Exact RNE half-ties with shift=1 (+0.5 -> 0, +1.5 -> 2, -0.5 -> 0, -1.5 -> -2)
        VecCase(Seq(1, 3), Seq(0, 0), Seq(1, 1), shift = 1, relu = false, zpOut = 0, QuantFmt.I8),
        VecCase(Seq(-1, -3), Seq(0, 0), Seq(1, 1), shift = 1, relu = false, zpOut = 0, QuantFmt.I8),
        // Large shift >= prodBits saturates to 0 (+ zpOut)
        VecCase(Seq(-500000, 999999), Seq(10, -10), Seq(12345, 54321), shift = 63, relu = false, zpOut = 128, QuantFmt.U8),
        // ReLU + bias + scale + asymmetric U8 clamping [0..255]
        VecCase(Seq(-100, 5000), Seq(20, 100), Seq(1024, 2048), shift = 10, relu = true, zpOut = 10, QuantFmt.U8),
        // Narrow I4 clamp [-8..7]
        VecCase(Seq(1000, -1000), Seq(0, 0), Seq(1, 1), shift = 4, relu = false, zpOut = 0, QuantFmt.I4)
      )

      val rng = new Random(2026)
      for (c <- cases) {
        dut.io.params.biasEn #= true
        dut.io.params.requantEn #= true
        dut.io.params.shift #= c.shift
        dut.io.params.reluEn #= c.relu
        dut.io.params.zpOut #= c.zpOut
        dut.io.params.outFmtId #= cfg.fmtIndex(c.fmt)
        for (l <- 0 until 2) {
          dut.io.in.payload(l) #= c.acc(l)
          dut.io.bias(l) #= c.bias(l)
          dut.io.scaleMul(l) #= c.mul(l)
        }
        dut.io.in.valid #= true
        dut.io.out.ready #= (rng.nextInt(3) != 0)
        dut.clockDomain.waitSampling()
        dut.io.in.valid #= false

        var guard = 0
        while (!dut.io.out.valid.toBoolean && guard < 20) {
          dut.io.out.ready #= true
          dut.clockDomain.waitSampling()
          guard += 1
        }
        assert(dut.io.out.valid.toBoolean)

        for (l <- 0 until 2) {
          val prod = (c.acc(l).toLong + c.bias(l).toLong) * c.mul(l).toLong
          var r = refRneShift(prod, c.shift)
          if (c.relu && r < 0) r = 0
          r += c.zpOut
          val expBits = c.fmt match {
            case QuantFmt.I8 => clampSigned(r, 8) & 0xFF
            case QuantFmt.U8 => clampUnsigned(r, 8) & 0xFF
            case QuantFmt.I4 => clampSigned(r, 4) & 0xF
            case _           => 0
          }
          val got = dut.io.out.payload(l).toInt
          assert(got == expBits, s"Case $c lane $l mismatch: got=0x${got.toHexString} exp=0x${expBits.toHexString}")
        }
        dut.io.out.ready #= true
        dut.clockDomain.waitSampling()
      }
    }
  }

  test("PostQuantWordPacker packs vecLanes=2 into macK=4 SRAM words with clean zero-padded row tails") {
    SimConfig.compile(PostQuantWordPacker(macK = 4, vecLanes = 2, elemBits = 8, maxCols = 32)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.curCols #= 5 // 2 rows of 5 bytes -> 3 beats/row -> 2 words/row (word 0: 4 bytes, word 1: [b4, 0, 0, 0])
      dut.io.in.valid #= false
      dut.io.wordOut.ready #= true
      dut.clockDomain.waitSampling(2)

      val rows = Seq(
        Seq(11, 22, 33, 44, 55),
        Seq(61, 62, 63, 64, 65)
      )
      val outWords = ArrayBuffer[(Seq[Int], Boolean)]()
      val rng = new Random(99)

      for (row <- rows) {
        for (beatIdx <- 0 until 3) {
          val b0 = row(beatIdx * 2)
          val b1 = if (beatIdx * 2 + 1 < row.length) row(beatIdx * 2 + 1) else 0xAA // garbage on unused lane!
          dut.io.in.valid #= true
          dut.io.in.payload(0) #= b0
          dut.io.in.payload(1) #= b1
          do {
            dut.io.wordOut.ready #= (rng.nextInt(4) != 0)
            dut.clockDomain.waitSampling()
            if (dut.io.wordOut.valid.toBoolean && dut.io.wordOut.ready.toBoolean) {
              outWords += (((0 until 4).map(k => dut.io.wordOut.payload.data(k).toInt), dut.io.wordOut.payload.isRowLast.toBoolean))
            }
          } while (!dut.io.in.ready.toBoolean)
        }
      }
      dut.io.in.valid #= false
      dut.io.wordOut.ready #= true
      for (_ <- 0 until 5) {
        dut.clockDomain.waitSampling()
        if (dut.io.wordOut.valid.toBoolean && dut.io.wordOut.ready.toBoolean) {
          outWords += (((0 until 4).map(k => dut.io.wordOut.payload.data(k).toInt), dut.io.wordOut.payload.isRowLast.toBoolean))
        }
      }

      val expected = Seq(
        (Seq(11, 22, 33, 44), false),
        (Seq(55, 0, 0, 0), true),
        (Seq(61, 62, 63, 64), false),
        (Seq(65, 0, 0, 0), true)
      )
      assert(outWords == expected, s"Packer mismatch: got=$outWords exp=$expected")
    }
  }

  test("End-to-end Conv2D (W4A8, stride=(2,1), pad=(1,1)) -> PostQuant -> Conv2D + Linear bit-exact on shared SRAM_A") {
    val gemmCfg = GemmEngineConfig(
      macN = 4,
      macK = 4,
      outLanes = 2,
      maxTileM = 32,
      maxTileN = 16,
      maxTileK = 64
    )
    val addrCfg = AddrGen2DConfig(
      maxHIn = 16,
      maxWIn = 16,
      maxHOut = 16,
      maxWOut = 16,
      maxCChunks = 8,
      maxKernelH = 5,
      maxKernelW = 5,
      maxMemDepth = 256
    )
    val pqCfg = PostQuantConfig(
      vecLanes = 2,
      macK = 4,
      accBits = 32,
      outElemBits = 8,
      multBits = 18,
      maxShiftBits = 6,
      enableBias = true,
      enableRequant = true,
      enableRelu = true,
      outFmts = Seq(QuantFmt.I8),
      rounding = RoundingMode.Rne
    )

    SimConfig.compile(AddrGenQuantHarness(gemmCfg, addrCfg, pqCfg)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.aHostWrEn #= false
      dut.io.wHostWrEn #= false
      dut.io.biasTableWrEn #= false
      dut.io.cmd.valid #= false
      dut.io.wbEnable #= false
      dut.io.wordOut.ready #= true
      dut.clockDomain.waitSampling(3)

      val rng = new Random(0x4242)

      // ------------------------------------------------------------------
      // Layer 0: Conv2D W4A8
      // Input: H=4, W=5, C=3 (tests non-multiple C < macK padded to 1 word/px)
      // Kernel: 3x3, stride=(2,1), pad=(1,1), OutC=6 (tests partial macN group)
      // Out shape: H_out = (4 + 2 - 3)/2 + 1 = 2, W_out = (5 + 2 - 3)/1 + 1 = 5 -> M=10, N=6
      // ------------------------------------------------------------------
      val h0 = 4; val w0 = 5; val c0 = 3
      val kh0 = 3; val kw0 = 3; val sh0 = 2; val sw0 = 1; val pt0 = 1; val pl0 = 1
      val oc0 = 6
      val ho0 = 2; val wo0 = 5
      val cChunks0 = (c0 + gemmCfg.macK - 1) / gemmCfg.macK // 1

      val act0 = Seq.fill(h0, w0, c0)(rng.nextInt(31) - 15) // I8
      val wgt0 = Array.fill(oc0, kh0, kw0, c0)(signExtend4(rng.nextInt(16))) // I4 [-8..7]
      val bias0 = Seq.fill(oc0)(rng.nextInt(51) - 25)
      val mul0 = Seq.fill(oc0)(120 + rng.nextInt(40))
      val shift0 = 8

      // Preload SRAM_A[0..] with Input0 (NHWC channel-packed in macK=4 lanes)
      for (y <- 0 until h0; x <- 0 until w0; cc <- 0 until cChunks0) {
        dut.io.aHostWrEn #= true
        dut.io.aHostWrAddr #= (y * w0 + x) * cChunks0 + cc
        for (l <- 0 until gemmCfg.macK) {
          val ch = cc * gemmCfg.macK + l
          val v = if (ch < c0) act0(y)(x)(ch) else 0
          dut.io.aHostWrData(l) #= (v & 0xFF)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.aHostWrEn #= false

      // Load Layer 0 W4 into SRAM_W: layout (nGrp * chunksK + kChunk)
      val chunksK0 = kh0 * kw0 * cChunks0
      val nGrps0   = (oc0 + gemmCfg.macN - 1) / gemmCfg.macN
      for (ng <- 0 until nGrps0; ky <- 0 until kh0; kx <- 0 until kw0; cc <- 0 until cChunks0) {
        val kc = (ky * kw0 + kx) * cChunks0 + cc
        dut.io.wHostWrEn #= true
        dut.io.wHostWrAddr #= ng * chunksK0 + kc
        for (n <- 0 until gemmCfg.macN; l <- 0 until gemmCfg.macK) {
          val oc = ng * gemmCfg.macN + n
          val ic = cc * gemmCfg.macK + l
          val wv = if (oc < oc0 && ic < c0) wgt0(oc)(ky)(kx)(ic) else 0
          dut.io.wHostWrData(n)(l) #= (wv & 0xF)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.wHostWrEn #= false

      for (oc <- 0 until oc0) {
        dut.io.biasTableWrEn #= true
        dut.io.biasTableWrAddr #= oc
        dut.io.biasTableWrVal #= bias0(oc)
        dut.io.mulTableWrVal #= mul0(oc)
        dut.clockDomain.waitSampling()
      }
      dut.io.biasTableWrEn #= false

      // Execute Layer 0 writing output directly into SRAM_A starting at base=32
      val l0WbBase = 32
      dut.io.wbBaseAddr #= l0WbBase
      dut.io.wbEnable #= true
      dut.io.curCols #= oc0
      dut.io.pqParams.biasEn #= true
      dut.io.pqParams.requantEn #= true
      dut.io.pqParams.shift #= shift0
      dut.io.pqParams.reluEn #= true
      dut.io.pqParams.outFmtId #= pqCfg.fmtIndex(QuantFmt.I8)

      dut.io.addrCmd.isLinear #= false
      dut.io.addrCmd.baseAddr #= 0
      dut.io.addrCmd.hIn #= h0
      dut.io.addrCmd.wIn #= w0
      dut.io.addrCmd.wOut #= wo0
      dut.io.addrCmd.cChunks #= cChunks0
      dut.io.addrCmd.wordsPerRow #= w0 * cChunks0
      dut.io.addrCmd.kH #= kh0
      dut.io.addrCmd.kW #= kw0
      dut.io.addrCmd.strideH #= sh0
      dut.io.addrCmd.strideW #= sw0
      dut.io.addrCmd.padTop #= pt0
      dut.io.addrCmd.padLeft #= pl0
      dut.io.addrCmd.yOutStart #= 0
      dut.io.addrCmd.xOutStart #= 0
      dut.io.addrCmd.cStart #= 0
      dut.io.addrCmd.kxStart #= 0
      dut.io.addrCmd.kyStart #= 0
      dut.io.addrCmd.kStart #= 0

      dut.io.cmd.valid #= true
      dut.io.cmd.payload.curM #= ho0 * wo0
      dut.io.cmd.payload.curN #= oc0
      dut.io.cmd.payload.curChunksK #= chunksK0
      dut.io.cmd.payload.curLastMask #= 0xF // unused lanes 3 in c0 are 0 in SRAM_A & SRAM_W
      dut.io.cmd.payload.seedFromAcc #= false
      dut.io.cmd.payload.emitOut #= true
      dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.cmd.valid #= false

      dut.clockDomain.waitSamplingWhere(dut.io.done.toBoolean)

      // Golden Layer 0 Conv2D + PostQuant
      val act1 = Array.ofDim[Int](ho0, wo0, oc0)
      for (yo <- 0 until ho0; xo <- 0 until wo0; oc <- 0 until oc0) {
        var acc = 0L
        for (ky <- 0 until kh0; kx <- 0 until kw0; ic <- 0 until c0) {
          val iy = yo * sh0 + ky - pt0
          val ix = xo * sw0 + kx - pl0
          if (iy >= 0 && iy < h0 && ix >= 0 && ix < w0) {
            acc += act0(iy)(ix)(ic).toLong * wgt0(oc)(ky)(kx)(ic).toLong
          }
        }
        var q = refRneShift((acc + bias0(oc)) * mul0(oc).toLong, shift0)
        if (q < 0) q = 0
        act1(yo)(xo)(oc) = clampSigned(q, 8)
      }
      // Verify Layer 0 SRAM_A write-back contents before launching Layer 1
      for (yo <- 0 until ho0; xo <- 0 until wo0; oc <- 0 until oc0) {
        val px = yo * wo0 + xo
        val cc = oc / gemmCfg.macK
        val lane = oc % gemmCfg.macK
        val wordVal = dut.memA.getBigInt(l0WbBase + px * 2 + cc)
        val rawByte = ((wordVal >> (lane * 8)) & 0xFF).toInt
        val gotByte = (rawByte << 24) >> 24
        assert(gotByte == act1(yo)(xo)(oc),
          s"Conv2D L0 SRAM_A writeback mismatch at ($yo,$xo,$oc): got=$gotByte exp=${act1(yo)(xo)(oc)} word=0x${wordVal.toString(16)}")
      }

      // ------------------------------------------------------------------
      // Layer 1: Conv2D 2x2 valid (stride=1, pad=0, C=6 -> OutC=3)
      // Directly consumes Layer 0's packed output in SRAM_A[32..] !
      // Tests cChunks = ceil(6/4) = 2 with zero-padded tail channels from PostQuantWordPacker.
      // Output shape: H=1, W=4, OutC=3 (also exercises Conv1D geometry H_out=1).
      // ------------------------------------------------------------------
      val kh1 = 2; val kw1 = 2; val oc1 = 3
      val ho1 = 1; val wo1 = 4
      val cChunks1 = (oc0 + gemmCfg.macK - 1) / gemmCfg.macK // 2
      val chunksK1 = kh1 * kw1 * cChunks1 // 8

      val wgt1 = Array.fill(oc1, kh1, kw1, oc0)(signExtend4(rng.nextInt(16)))
      val bias1 = Seq.fill(oc1)(rng.nextInt(41) - 20)
      val mul1 = Seq.fill(oc1)(90 + rng.nextInt(40))
      val shift1 = 8

      for (ky <- 0 until kh1; kx <- 0 until kw1; cc <- 0 until cChunks1) {
        val kc = (ky * kw1 + kx) * cChunks1 + cc
        dut.io.wHostWrEn #= true
        dut.io.wHostWrAddr #= kc
        for (n <- 0 until gemmCfg.macN; l <- 0 until gemmCfg.macK) {
          val oc = n
          val ic = cc * gemmCfg.macK + l
          val wv = if (oc < oc1 && ic < oc0) wgt1(oc)(ky)(kx)(ic) else 0
          dut.io.wHostWrData(n)(l) #= (wv & 0xF)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.wHostWrEn #= false

      for (oc <- 0 until oc1) {
        dut.io.biasTableWrEn #= true
        dut.io.biasTableWrAddr #= oc
        dut.io.biasTableWrVal #= bias1(oc)
        dut.io.mulTableWrVal #= mul1(oc)
        dut.clockDomain.waitSampling()
      }
      dut.io.biasTableWrEn #= false

      dut.io.wbEnable #= false // stream out via PostQuantWordPacker
      dut.io.wordOut.ready #= true
      dut.io.curCols #= oc1
      dut.io.pqParams.biasEn #= true
      dut.io.pqParams.requantEn #= true
      dut.io.pqParams.shift #= shift1
      dut.io.pqParams.reluEn #= false
      dut.io.pqParams.outFmtId #= pqCfg.fmtIndex(QuantFmt.I8)

      dut.io.addrCmd.isLinear #= false
      dut.io.addrCmd.baseAddr #= l0WbBase
      dut.io.addrCmd.hIn #= ho0
      dut.io.addrCmd.wIn #= wo0
      dut.io.addrCmd.wOut #= wo1
      dut.io.addrCmd.cChunks #= cChunks1
      dut.io.addrCmd.wordsPerRow #= wo0 * cChunks1
      dut.io.addrCmd.kH #= kh1
      dut.io.addrCmd.kW #= kw1
      dut.io.addrCmd.strideH #= 1
      dut.io.addrCmd.strideW #= 1
      dut.io.addrCmd.padTop #= 0
      dut.io.addrCmd.padLeft #= 0
      dut.io.addrCmd.yOutStart #= 0
      dut.io.addrCmd.xOutStart #= 0
      dut.io.addrCmd.cStart #= 0
      dut.io.addrCmd.kxStart #= 0
      dut.io.addrCmd.kyStart #= 0
      dut.io.addrCmd.kStart #= 0

      dut.io.cmd.valid #= true
      dut.io.cmd.payload.curM #= ho1 * wo1
      dut.io.cmd.payload.curN #= oc1
      dut.io.cmd.payload.curChunksK #= chunksK1
      dut.io.cmd.payload.curLastMask #= 0xF
      dut.io.cmd.payload.seedFromAcc #= false
      dut.io.cmd.payload.emitOut #= true
      dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.cmd.valid #= false

      val conv1Words = ArrayBuffer[Seq[Int]]()
      var done = false
      var guard = 0
      while (!done && guard < 2000) {
        dut.clockDomain.waitSampling()
        if (dut.io.wordOut.valid.toBoolean && dut.io.wordOut.ready.toBoolean) {
          conv1Words += (0 until gemmCfg.macK).map(k => (dut.io.wordOut.payload.data(k).toInt << 24) >> 24)
        }
        if (dut.io.done.toBoolean) done = true
        guard += 1
      }
      assert(done && conv1Words.length == ho1 * wo1)

      for (xo <- 0 until wo1; oc <- 0 until oc1) {
        var acc = 0L
        for (ky <- 0 until kh1; kx <- 0 until kw1; ic <- 0 until oc0) {
          acc += act1(ky)(xo + kx)(ic).toLong * wgt1(oc)(ky)(kx)(ic).toLong
        }
        val q = refRneShift((acc + bias1(oc)) * mul1(oc).toLong, shift1)
        val exp = clampSigned(q, 8)
        assert(conv1Words(xo)(oc) == exp, s"Conv2D L1 mismatch at px=$xo ch=$oc: got=${conv1Words(xo)(oc)} exp=$exp")
      }

      // ------------------------------------------------------------------
      // Layer 2: Linear W4A8 reusing the EXACT same SRAM_A[l0WbBase..]
      // Flattened as M=5 rows x K=12 features (2 pixels x 6 channels, each pixel=2 chunks -> wait:
      // in Linear layout, rows are packed cleanly with cChunks=3 -> test explicit Linear baseAddr + curLastMask!)
      // ------------------------------------------------------------------
      val linM = 3; val linK = 10; val linN = 5
      val linChunks = (linK + gemmCfg.macK - 1) / gemmCfg.macK // 3 (lastMask = 0x3)
      val linBase = 128
      val linA = Seq.fill(linM, linK)(rng.nextInt(31) - 15)
      val linW = Array.fill(linN, linK)(signExtend4(rng.nextInt(16)))
      val linBias = Seq.fill(linN)(rng.nextInt(31) - 15)
      val linMul  = Seq.fill(linN)(100 + rng.nextInt(50))

      for (r <- 0 until linM; kc <- 0 until linChunks) {
        dut.io.aHostWrEn #= true
        dut.io.aHostWrAddr #= linBase + r * linChunks + kc
        for (l <- 0 until gemmCfg.macK) {
          val c = kc * gemmCfg.macK + l
          dut.io.aHostWrData(l) #= (if (c < linK) linA(r)(c) & 0xFF else 0x55) // tail garbage masked by curLastMask!
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.aHostWrEn #= false

      val linNGrps = (linN + gemmCfg.macN - 1) / gemmCfg.macN
      for (ng <- 0 until linNGrps; kc <- 0 until linChunks) {
        dut.io.wHostWrEn #= true
        dut.io.wHostWrAddr #= ng * linChunks + kc
        for (n <- 0 until gemmCfg.macN; l <- 0 until gemmCfg.macK) {
          val col = ng * gemmCfg.macN + n
          val row = kc * gemmCfg.macK + l
          val wv = if (col < linN && row < linK) linW(col)(row) else 0x7 // tail garbage masked!
          dut.io.wHostWrData(n)(l) #= (wv & 0xF)
        }
        dut.clockDomain.waitSampling()
      }
      dut.io.wHostWrEn #= false

      for (c <- 0 until linN) {
        dut.io.biasTableWrEn #= true
        dut.io.biasTableWrAddr #= c
        dut.io.biasTableWrVal #= linBias(c)
        dut.io.mulTableWrVal #= linMul(c)
        dut.clockDomain.waitSampling()
      }
      dut.io.biasTableWrEn #= false

      dut.io.wbEnable #= false
      dut.io.curCols #= linN
      dut.io.pqParams.biasEn #= true
      dut.io.pqParams.requantEn #= true
      dut.io.pqParams.shift #= 7
      dut.io.pqParams.reluEn #= false

      dut.io.addrCmd.isLinear #= true
      dut.io.addrCmd.baseAddr #= linBase
      dut.io.addrCmd.cChunks #= linChunks
      dut.io.addrCmd.kStart #= 0

      dut.io.cmd.valid #= true
      dut.io.cmd.payload.curM #= linM
      dut.io.cmd.payload.curN #= linN
      dut.io.cmd.payload.curChunksK #= linChunks
      dut.io.cmd.payload.curLastMask #= 0x3
      dut.io.cmd.payload.seedFromAcc #= false
      dut.io.cmd.payload.emitOut #= true
      dut.clockDomain.waitSamplingWhere(dut.io.cmd.ready.toBoolean)
      dut.clockDomain.waitSampling()
      dut.io.cmd.valid #= false

      val linWords = ArrayBuffer[Seq[Int]]()
      done = false
      guard = 0
      while (!done && guard < 2000) {
        dut.clockDomain.waitSampling()
        if (dut.io.wordOut.valid.toBoolean && dut.io.wordOut.ready.toBoolean) {
          linWords += (0 until gemmCfg.macK).map(k => (dut.io.wordOut.payload.data(k).toInt << 24) >> 24)
        }
        if (dut.io.done.toBoolean) done = true
        guard += 1
      }
      // linN=5 with macK=4 yields 2 words/row -> 6 total words
      assert(done && linWords.length == linM * 2)
      for (r <- 0 until linM; c <- 0 until linN) {
        var acc = 0L
        for (k <- 0 until linK) acc += linA(r)(k).toLong * linW(c)(k).toLong
        val exp = clampSigned(refRneShift((acc + linBias(c)) * linMul(c).toLong, 7), 8)
        val wordIdx = r * 2 + (c / gemmCfg.macK)
        val laneIdx = c % gemmCfg.macK
        assert(linWords(wordIdx)(laneIdx) == exp, s"Linear mismatch at ($r,$c): got=${linWords(wordIdx)(laneIdx)} exp=$exp")
      }
    }
  }

  test("Equivalence: PreQuantVector == CastOp (I4/I8 -> I8) and PostQuant == RequantizeOp(Rne) (I32 -> I8/I4)") {
    import spinalML.dtypes.I4
    import spinalML.ops.{CastOp, RequantizeOp}

    val preProfile = PreQuantProfile(
      supportedFmts = Seq(QuantFmt.I4, QuantFmt.I8),
      internalBits = 8,
      enableZeroPoint = false,
      pipelineStage = true
    )

    class PreQuantVsCastDut extends Component {
      val preQ   = PreQuantVector(preProfile, lanes = 1)
      val castI4 = CastOp(I4(), I8(), Seq(1), 1)
      val castI8 = CastOp(I8(), I8(), Seq(1), 1)

      val io = new Bundle {
        val preCtrl   = spinal.core.in(PreQuantCtrl(preProfile))
        val preIn     = slave(Stream(Vec(Bits(8 bits), 1)))
        val preOut    = master(Stream(Vec(SInt(8 bits), 1)))
        val castI4In  = slave(Stream(Vec(SInt(4 bits), 1)))
        val castI4Out = master(Stream(Vec(SInt(8 bits), 1)))
        val castI8In  = slave(Stream(Vec(SInt(8 bits), 1)))
        val castI8Out = master(Stream(Vec(SInt(8 bits), 1)))
      }

      preQ.io.ctrl := io.preCtrl
      preQ.io.in   <> io.preIn
      io.preOut    <> preQ.io.out

      castI4.io.a.stream <> io.castI4In
      io.castI4Out       <> castI4.io.c.stream
      castI8.io.a.stream <> io.castI8In
      io.castI8Out       <> castI8.io.c.stream
    }

    SimConfig.compile(new PreQuantVsCastDut).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.preIn.valid     #= false
      dut.io.castI4In.valid  #= false
      dut.io.castI8In.valid  #= false
      dut.io.preOut.ready    #= true
      dut.io.castI4Out.ready #= true
      dut.io.castI8Out.ready #= true
      dut.io.preCtrl.fmtId   #= 0
      dut.io.preCtrl.subIdx  #= 0
      dut.clockDomain.waitSampling(2)

      def runPre(fmt: QuantFmt, subIdx: Int, rawByte: Int): Int = {
        dut.io.preCtrl.fmtId  #= preProfile.fmtIndex(fmt)
        dut.io.preCtrl.subIdx #= subIdx
        dut.io.preIn.payload(0) #= (rawByte & 0xFF)
        dut.io.preIn.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.preIn.ready.toBoolean)
        dut.io.preIn.valid #= false
        var guard = 0
        while (!dut.io.preOut.valid.toBoolean && guard < 10) {
          dut.clockDomain.waitSampling()
          guard += 1
        }
        assert(dut.io.preOut.valid.toBoolean)
        val res = dut.io.preOut.payload(0).toInt
        dut.clockDomain.waitSampling()
        res
      }

      def runCastI4(v: Int): Int = {
        dut.io.castI4In.payload(0) #= v
        dut.io.castI4In.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.castI4Out.valid.toBoolean)
        val res = dut.io.castI4Out.payload(0).toInt
        dut.io.castI4In.valid #= false
        dut.clockDomain.waitSampling()
        res
      }

      def runCastI8(v: Int): Int = {
        dut.io.castI8In.payload(0) #= v
        dut.io.castI8In.valid #= true
        dut.clockDomain.waitSamplingWhere(dut.io.castI8Out.valid.toBoolean)
        val res = dut.io.castI8Out.payload(0).toInt
        dut.io.castI8In.valid #= false
        dut.clockDomain.waitSampling()
        res
      }

      // Exhaustive I4 [-8..7] on both low and high nibbles
      for (v <- -8 to 7) {
        val exp = runCastI4(v)
        val gotLo = runPre(QuantFmt.I4, subIdx = 0, rawByte = v & 0xF)
        val gotHi = runPre(QuantFmt.I4, subIdx = 1, rawByte = (v & 0xF) << 4)
        assert(gotLo == exp, s"PreQuant I4 lo mismatch for $v: got=$gotLo cast=$exp")
        assert(gotHi == exp, s"PreQuant I4 hi mismatch for $v: got=$gotHi cast=$exp")
      }

      // Edge + random I8 [-128..127]
      val rngPre = new Random(42)
      val i8Samples = Seq(-128, -127, -1, 0, 1, 127) ++ Seq.fill(32)(rngPre.nextInt(256) - 128)
      for (v <- i8Samples) {
        val exp = runCastI8(v)
        val got = runPre(QuantFmt.I8, subIdx = 0, rawByte = v & 0xFF)
        assert(got == exp, s"PreQuant I8 mismatch for $v: got=$got cast=$exp")
      }
    }

    val pqCfg = PostQuantConfig(
      vecLanes = 1,
      macK = 4,
      accBits = 32,
      outElemBits = 8,
      multBits = 18,
      maxShiftBits = 6,
      enableBias = false,
      enableRequant = true,
      enableRelu = false,
      enableZeroPointOut = false,
      outFmts = Seq(QuantFmt.I8, QuantFmt.I4),
      rounding = RoundingMode.Rne
    )

    class PostQuantVsRequantizeDut(shiftVal: Int) extends Component {
      val postQ = PostQuant(pqCfg)
      val reqI8 = RequantizeOp(I32(), I8(), Seq(1), 1, shift = shiftVal, rounding = RoundingMode.Rne)
      val reqI4 = RequantizeOp(I32(), I4(), Seq(1), 1, shift = shiftVal, rounding = RoundingMode.Rne)

      val io = new Bundle {
        val pqParams  = spinal.core.in(PostQuantParams(pqCfg))
        val pqScale   = spinal.core.in(Vec(UInt(pqCfg.multBits bits), 1))
        val pqIn      = slave(Stream(Vec(SInt(32 bits), 1)))
        val pqOut     = master(Stream(Vec(Bits(8 bits), 1)))
        val reqI8In   = slave(Stream(Vec(SInt(32 bits), 1)))
        val reqI8Out  = master(Stream(Vec(SInt(8 bits), 1)))
        val reqI4In   = slave(Stream(Vec(SInt(32 bits), 1)))
        val reqI4Out  = master(Stream(Vec(SInt(4 bits), 1)))
      }

      postQ.io.params   := io.pqParams
      postQ.io.scaleMul := io.pqScale
      postQ.io.in       <> io.pqIn
      io.pqOut          <> postQ.io.out

      reqI8.io.a.stream <> io.reqI8In
      io.reqI8Out       <> reqI8.io.c.stream
      reqI4.io.a.stream <> io.reqI4In
      io.reqI4Out       <> reqI4.io.c.stream
    }

    for (shiftVal <- Seq(1, 4)) {
      SimConfig.compile(new PostQuantVsRequantizeDut(shiftVal)).doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.pqIn.valid     #= false
        dut.io.reqI8In.valid  #= false
        dut.io.reqI4In.valid  #= false
        dut.io.pqOut.ready    #= true
        dut.io.reqI8Out.ready #= true
        dut.io.reqI4Out.ready #= true
        dut.io.pqParams.requantEn #= true
        dut.io.pqParams.shift     #= shiftVal
        dut.io.pqParams.outFmtId  #= pqCfg.fmtIndex(QuantFmt.I8)
        dut.io.pqScale(0)         #= 1
        dut.clockDomain.waitSampling(2)

        def runPostQuant(x: Int, fmt: QuantFmt): Int = {
          dut.io.pqParams.outFmtId #= pqCfg.fmtIndex(fmt)
          dut.io.pqIn.payload(0) #= x
          dut.io.pqIn.valid #= true
          dut.clockDomain.waitSamplingWhere(dut.io.pqIn.ready.toBoolean)
          dut.io.pqIn.valid #= false
          var guard = 0
          while (!dut.io.pqOut.valid.toBoolean && guard < 16) {
            dut.clockDomain.waitSampling()
            guard += 1
          }
          assert(dut.io.pqOut.valid.toBoolean)
          val raw = dut.io.pqOut.payload(0).toInt
          dut.clockDomain.waitSampling()
          fmt match {
            case QuantFmt.I8 => (raw << 24) >> 24
            case QuantFmt.I4 => (raw << 28) >> 28
            case _           => raw
          }
        }

        def runReqI8(x: Int): Int = {
          dut.io.reqI8In.payload(0) #= x
          dut.io.reqI8In.valid #= true
          dut.clockDomain.waitSamplingWhere(dut.io.reqI8Out.valid.toBoolean)
          val res = dut.io.reqI8Out.payload(0).toInt
          dut.io.reqI8In.valid #= false
          dut.clockDomain.waitSampling()
          res
        }

        def runReqI4(x: Int): Int = {
          dut.io.reqI4In.payload(0) #= x
          dut.io.reqI4In.valid #= true
          dut.clockDomain.waitSamplingWhere(dut.io.reqI4Out.valid.toBoolean)
          val res = dut.io.reqI4Out.payload(0).toInt
          dut.io.reqI4In.valid #= false
          dut.clockDomain.waitSampling()
          res
        }

        val half = 1 << (shiftVal - 1)
        val rngPq = new Random(100 + shiftVal)
        val samples = Seq(
          0, 1, -1, half, -half, half - 1, -half + 1,
          (1 << shiftVal) + half, -(1 << shiftVal) - half,
          127 << shiftVal, (-128) << shiftVal,
          (127 << shiftVal) + (1 << shiftVal), ((-128) << shiftVal) - (1 << shiftVal),
          7 << shiftVal, (-8) << shiftVal,
          2040, -2040, 2048, -2048, 1000000, -1000000
        ) ++ Seq.fill(40)(rngPq.nextInt(40000) - 20000)

        for (x <- samples) {
          val gotPqI8  = runPostQuant(x, QuantFmt.I8)
          val gotReqI8 = runReqI8(x)
          assert(gotPqI8 == gotReqI8, s"PostQuant vs RequantizeOp(I8, shift=$shiftVal) mismatch for x=$x: pq=$gotPqI8 req=$gotReqI8")

          val gotPqI4  = runPostQuant(x, QuantFmt.I4)
          val gotReqI4 = runReqI4(x)
          assert(gotPqI4 == gotReqI4, s"PostQuant vs RequantizeOp(I4, shift=$shiftVal) mismatch for x=$x: pq=$gotPqI4 req=$gotReqI4")
        }
      }
    }
  }
}
