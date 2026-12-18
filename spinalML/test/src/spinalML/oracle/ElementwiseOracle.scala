// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.activations.ReLUOp
import spinalML.dtypes.{BF16, I8}
import spinalML.ops.AddOp
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** Elementwise RTL oracle trace generators (ReLU, Add). */
object ElementwiseOracle {

  private def genI8Values(n: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeSIntBits(v, 8))
  }

  private def genBf16Values(n: Int, fixed: Seq[Double], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)((rng.nextDouble() * 16.0) - 8.0)
    vals.take(n).map(v => encodeFloatBits(8, 7, v))
  }

  val specs: Seq[OracleSpec] = Seq(
    OracleSpec("relu_i8_lanes2", "relu", cfg => runReluI8(cfg)),
    OracleSpec("relu_bf16_lanes2", "relu", cfg => runReluBf16(cfg)),
    OracleSpec("add_i8_lanes2", "add", cfg => runAddI8(cfg)),
    OracleSpec("add_bf16_lanes2", "add", cfg => runAddBf16(cfg))
  )

  private def runReluI8(cfg: OracleConfig): Unit = {
    val shape = Seq(16)
    val lanes = 2
    val rng = new Random(cfg.seed ^ 0x1001L)
    val xBits = genI8Values(16, -128, 127, Seq(0, -1, 1, -128, 127, -42, 42, -17), rng)
    var yBits = Seq.empty[Long]

    simConfig("relu_i8_lanes2").compile(ReLUOp(I8(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, lanes, rng) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, 16, lanes, rng)
      drv.join()
    }
    writeCaseJson(cfg.outDir, "relu_i8_lanes2", "relu", "I8", "I8", cfg.seed,
      Map("lanes" -> lanes), Seq(("x", shape, xBits)), Seq(("y", shape, yBits)))
  }

  private def runReluBf16(cfg: OracleConfig): Unit = {
    val shape = Seq(16)
    val lanes = 2
    val rng = new Random(cfg.seed ^ 0x1002L)
    val xBits = genBf16Values(16, Seq(0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -127.5, 127.5), rng)
    var yBits = Seq.empty[Long]

    simConfig("relu_bf16_lanes2").compile(ReLUOp(BF16(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.x.stream.valid #= false
      dut.io.y.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drv = fork { driveTensor(dut.io.x, dut.clockDomain, xBits, lanes, rng) }
      yBits = collectTensor(dut.io.y, dut.clockDomain, 16, lanes, rng)
      drv.join()
    }
    writeCaseJson(cfg.outDir, "relu_bf16_lanes2", "relu", "BF16", "BF16", cfg.seed,
      Map("lanes" -> lanes), Seq(("x", shape, xBits)), Seq(("y", shape, yBits)))
  }

  private def runAddI8(cfg: OracleConfig): Unit = {
    val shape = Seq(16)
    val lanes = 2
    val rng = new Random(cfg.seed ^ 0x2001L)
    // Stay in [-60..60] for exact signed sum without 8-bit wrap
    val aBits = genI8Values(16, -60, 60, Seq(0, -1, 1, -60, 60, 15, -32, 40), rng)
    val bBits = genI8Values(16, -60, 60, Seq(0, 1, -1, -60, 60, -15, 32, -40), rng)
    var cBits = Seq.empty[Long]

    simConfig("add_i8_lanes2").compile(AddOp(I8(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(cfg.seed ^ 0x2002L)) }
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, lanes, new Random(cfg.seed ^ 0x2003L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, 16, lanes, rng)
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, "add_i8_lanes2", "add", "I8", "I8", cfg.seed,
      Map("lanes" -> lanes), Seq(("a", shape, aBits), ("b", shape, bBits)), Seq(("c", shape, cBits)))
  }

  private def runAddBf16(cfg: OracleConfig): Unit = {
    val shape = Seq(16)
    val lanes = 2
    val rng = new Random(cfg.seed ^ 0x2004L)
    val aBits = genBf16Values(16, Seq(0.0, -1.0, 1.5, -3.25, 0.125, 64.0, -64.0, 2.5), rng)
    val bBits = genBf16Values(16, Seq(0.0, 1.0, 2.5, 3.25, -0.125, 1.0, -1.0, -2.5), rng)
    var cBits = Seq.empty[Long]

    simConfig("add_bf16_lanes2").compile(AddOp(BF16(), shape, lanes)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.io.a.stream.valid #= false
      dut.io.b.stream.valid #= false
      dut.io.c.stream.ready #= false
      dut.clockDomain.waitSampling(3)
      val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(cfg.seed ^ 0x2005L)) }
      val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, lanes, new Random(cfg.seed ^ 0x2006L)) }
      cBits = collectTensor(dut.io.c, dut.clockDomain, 16, lanes, rng)
      drvA.join()
      drvB.join()
    }
    writeCaseJson(cfg.outDir, "add_bf16_lanes2", "add", "BF16", "BF16", cfg.seed,
      Map("lanes" -> lanes), Seq(("a", shape, aBits), ("b", shape, bBits)), Seq(("c", shape, cBits)))
  }
}
