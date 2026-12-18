// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinal.core._
import spinal.core.sim._
import spinalML.dtypes.{BF16, I8, I32}
import spinalML.layers.LinearLayer
import spinalML.oracle.OracleHarness._

import scala.util.Random

/** GEMM/Linear RTL oracle trace generators compared against PyTorch CPU `F.linear`. */
object GemmConvOracle {

  val specs: Seq[OracleSpec] = Seq(
    OracleSpec("linear_i8_m3k4n2", "linear", cfg => runLinearI8(cfg)),
    OracleSpec("linear_bf16_m3k4n2", "linear", cfg => runLinearBf16(cfg))
  )

  private def transposeRowMajor(flat: Seq[Long], rows: Int, cols: Int): Seq[Long] =
    for (c <- 0 until cols; r <- 0 until rows) yield flat(r * cols + c)

  private def runLinearI8(cfg: OracleConfig): Unit = {
    val (m, k, n, lanes) = (3, 4, 2, 2)
    val rng = new Random(cfg.seed ^ 0x3001L)
    val aFixed = Seq(1, -2, 3, -4, 0, 127, -128, 1)
    val wFixed = Seq(2, -1, 0, 3, -5, 4, 1, -2)
    val bFixed = Seq(10, -25)
    val aBits = (aFixed ++ Seq.fill(m * k - aFixed.length)(rng.nextInt(256) - 128)).map(encodeSIntBits(_, 8))
    val wBits = (wFixed ++ Seq.fill(k * n - wFixed.length)(rng.nextInt(256) - 128)).map(encodeSIntBits(_, 8))
    val bBits = bFixed.map(encodeSIntBits(_, 32))
    val wColMajor = transposeRowMajor(wBits, k, n)
    var yBits = Seq.empty[Long]

    simConfig("linear_i8_m3k4n2")
      .compile(LinearLayer(I8(), I8(), I32(), Seq(m, k), Seq(k, n), lanes = lanes))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.biasReArm #= false
        dut.io.a.stream.valid #= false
        dut.io.w.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvW = fork { driveTensor(dut.io.w, dut.clockDomain, wColMajor, lanes, new Random(cfg.seed ^ 0x3002L)) }
        val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(cfg.seed ^ 0x3003L)) }
        val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(cfg.seed ^ 0x3004L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, m * n, 1, rng)
        drvW.join()
        drvB.join()
        drvA.join()
      }

    writeCaseJson(cfg.outDir, "linear_i8_m3k4n2", "linear", "I8", "I32", cfg.seed,
      Map("M" -> m, "K" -> k, "N" -> n, "lanes" -> lanes),
      Seq(("a", Seq(m, k), aBits), ("w", Seq(k, n), wBits), ("b", Seq(1, n), bBits)),
      Seq(("y", Seq(m, n), yBits)))
  }

  private def runLinearBf16(cfg: OracleConfig): Unit = {
    val (m, k, n, lanes) = (3, 4, 2, 2)
    val rng = new Random(cfg.seed ^ 0x3010L)
    val aVals = Seq(1.0, -2.0, 0.5, 4.0, 0.0, 1.25, -0.5, 2.0, 3.0, -1.5, 0.25, -2.0)
    val wVals = Seq(0.5, 1.5, -1.0, 2.0, -0.5, 0.25, 1.0, -1.25)
    val bVals = Seq(0.5, -1.25)
    val aBits = aVals.map(v => encodeFloatBits(8, 7, v))
    val wBits = wVals.map(v => encodeFloatBits(8, 7, v))
    val bBits = bVals.map(v => encodeFloatBits(8, 7, v))
    val wColMajor = transposeRowMajor(wBits, k, n)
    var yBits = Seq.empty[Long]

    simConfig("linear_bf16_m3k4n2")
      .compile(LinearLayer(BF16(), BF16(), BF16(), Seq(m, k), Seq(k, n), lanes = lanes))
      .doSim { dut =>
        dut.clockDomain.forkStimulus(10)
        dut.io.reArm #= false
        dut.io.biasReArm #= false
        dut.io.a.stream.valid #= false
        dut.io.w.stream.valid #= false
        dut.io.b.stream.valid #= false
        dut.io.y.stream.ready #= false
        dut.clockDomain.waitSampling(3)

        val drvW = fork { driveTensor(dut.io.w, dut.clockDomain, wColMajor, lanes, new Random(cfg.seed ^ 0x3011L)) }
        val drvB = fork { driveTensor(dut.io.b, dut.clockDomain, bBits, 1, new Random(cfg.seed ^ 0x3012L)) }
        val drvA = fork { driveTensor(dut.io.a, dut.clockDomain, aBits, lanes, new Random(cfg.seed ^ 0x3013L)) }
        yBits = collectTensor(dut.io.y, dut.clockDomain, m * n, 1, rng)
        drvW.join()
        drvB.join()
        drvA.join()
      }

    writeCaseJson(cfg.outDir, "linear_bf16_m3k4n2", "linear", "BF16", "BF16", cfg.seed,
      Map("M" -> m, "K" -> k, "N" -> n, "lanes" -> lanes),
      Seq(("a", Seq(m, k), aBits), ("w", Seq(k, n), wBits), ("b", Seq(1, n), bBits)),
      Seq(("y", Seq(m, n), yBits)))
  }
}
