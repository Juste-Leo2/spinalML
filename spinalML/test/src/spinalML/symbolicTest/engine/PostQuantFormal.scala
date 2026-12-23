// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinalML.RoundingMode
import spinalML.engine.{PostQuant, PostQuantConfig, PostQuantWordPacker, QuantFmt}

/**
 * Formal verification of [[PostQuant]] pipeline handshakes (1-to-1 token conservation,
 * backpressure stability, zero-drop/zero-duplication).
 */
class PostQuantStreamFormal extends Component {
  val cfg = PostQuantConfig(
    vecLanes = 1, macK = 4, accBits = 16, outElemBits = 8, multBits = 8, maxShiftBits = 4,
    enableBias = false, enableRequant = true, enableRelu = true,
    outFmts = Seq(QuantFmt.I8), rounding = RoundingMode.Rne
  )
  val dut = FormalDut(PostQuant(cfg))

  dut.io.params.requantEn := True
  dut.io.params.shift     := 0
  dut.io.params.reluEn    := True
  dut.io.params.outFmtId  := 0
  dut.io.scaleMul.foreach(_ := 1)
  anyseq(dut.io.in.valid)
  dut.io.in.payload.foreach(_ := 0)
  anyseq(dut.io.out.ready)

  assumeInitial(clockDomain.isResetActive)

  when(pastValid() && past(dut.io.in.valid) && !past(dut.io.in.ready)) {
    assume(dut.io.in.valid)
  }

  val inFlight = Reg(UInt(4 bits)) init (0)
  switch(dut.io.in.fire ## dut.io.out.fire) {
    is(B"10") { inFlight := inFlight + 1 }
    is(B"01") { inFlight := inFlight - 1 }
    default   {}
  }

  when(pastValid()) {
    assert(inFlight <= 5)
    when(inFlight === 0) {
      assert(!dut.io.out.valid)
    }
    when(past(dut.io.out.valid) && !past(dut.io.out.ready)) {
      assert(dut.io.out.valid)
      assert(dut.io.out.payload === past(dut.io.out.payload))
    }
  }

  cover(dut.io.in.fire)
  cover(dut.io.out.fire)
}

/**
 * Formal verification of [[PostQuantWordPacker]] word grouping, zero-padded tail lanes,
 * `isRowLast` alignment, and Stream stability under backpressure.
 */
class PostQuantWordPackerFormal extends Component {
  val dut = FormalDut(PostQuantWordPacker(macK = 4, vecLanes = 2, elemBits = 8, maxCols = 8))

  anyseq(dut.io.curCols)
  anyseq(dut.io.in.valid)
  anyseq(dut.io.in.payload)
  anyseq(dut.io.wordOut.ready)

  val colCnt    = dut.colCnt.pull()
  val subIdx    = dut.subIdx.pull()
  val wordValid = dut.wordValid.pull()

  assumeInitial(clockDomain.isResetActive)

  // Keep curCols constant for the tile row (>= 1)
  val lockedCols = Reg(UInt(4 bits)) init (3)
  assume(dut.io.curCols >= 1 && dut.io.curCols <= 6)
  when(pastValid() && colCnt =/= 0) {
    assume(dut.io.curCols === past(dut.io.curCols))
  }
  when(pastValid() && past(dut.io.in.valid) && !past(dut.io.in.ready)) {
    assume(dut.io.in.valid)
    assume(dut.io.in.payload === past(dut.io.in.payload))
  }

  when(pastValid()) {
    assert(colCnt < dut.io.curCols || colCnt === 0)
    assert(dut.io.wordOut.valid === wordValid)
    when(past(dut.io.wordOut.valid) && !past(dut.io.wordOut.ready)) {
      assert(dut.io.wordOut.valid)
      assert(dut.io.wordOut.payload === past(dut.io.wordOut.payload))
    }
    when(dut.io.wordOut.valid && dut.io.wordOut.payload.isRowLast) {
      assert(colCnt === 0)
      assert(subIdx === 0)
    }
  }

  cover(dut.io.wordOut.fire && dut.io.wordOut.payload.isRowLast && dut.io.curCols === 3)
  cover(dut.io.wordOut.fire && !dut.io.wordOut.payload.isRowLast && dut.io.curCols === 5)
}

object PostQuantFormal {
  def main(args: Array[String]): Unit = {
    val cfg = FormalConfig
      .withSymbiYosys
      .withBMC(10)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.Boolector)))
      .workspacePath("formal")
    cfg.doVerify(new PostQuantStreamFormal, "post_quant_stream_formal")
    cfg.doVerify(new PostQuantWordPackerFormal, "post_quant_word_packer_formal")
  }
}
