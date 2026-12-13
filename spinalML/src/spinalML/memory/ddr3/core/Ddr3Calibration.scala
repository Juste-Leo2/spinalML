package ddr3

import spinal.core._
import spinal.lib.CountOne

/**
 * Serialized 8-cycle rotation scorer used by read calibration:
 * rotates the 128-bit capture 16 bits left each cycle for r = 0..7 and evaluates
 * a single 8x16-bit equality comparator against trainPat to minimize LUTs.
 */
private[ddr3] class Ddr3RotationScorer(trainPat: Bits) extends Area {
  val trainLatch = Reg(Bits(128 bits)) init(0)

  private val eqBits = Bits(8 bits)
  for (i <- 0 until 8) {
    eqBits(i) := (trainLatch(i * 16 + 15 downto i * 16) === trainPat(i * 16 + 15 downto i * 16))
  }
  private val curScore = CountOne(eqBits).resize(4)

  val sweepScore = Reg(UInt(4 bits)) init(0)
  val sweepRot   = Reg(UInt(3 bits)) init(0)
  val sweepMiss  = Reg(Bits(8 bits)) init(0)

  def evalStep(rotIdx: UInt): Unit = {
    when(rotIdx === 0 || curScore > sweepScore) {
      sweepScore := curScore
      sweepRot   := rotIdx
      sweepMiss  := ~eqBits
    }
    trainLatch := trainLatch(111 downto 0) ## trainLatch(127 downto 112)
  }

  def resetScorer(): Unit = {
    sweepScore := 0
    sweepRot   := 0
    sweepMiss  := 0
    trainLatch := 0
  }
}
