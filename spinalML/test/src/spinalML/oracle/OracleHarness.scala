// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import spinal.core._
import spinal.core.sim._
import spinalML.RoundingMode
import spinalML.dtypes.FloatML
import spinalML.tensors.Tensor
import spinalML.utils.MathLUTs

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/** Shared simulation, bit-packing, and JSON trace export utilities for Python/PyTorch oracle tests. */
object OracleHarness {

  case class OracleConfig(
    outDir: Path,
    seed: Long,
    filter: Option[String]
  )

  case class OracleSpec(
    caseId: String,
    op: String,
    run: OracleConfig => Unit
  )

  def parseArgs(args: Array[String], defaultOut: String = "out/oracle"): OracleConfig = {
    var outDir = java.nio.file.Paths.get(defaultOut)
    var seed   = 42L
    var filter: Option[String] = None
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--out" if i + 1 < args.length =>
          outDir = java.nio.file.Paths.get(args(i + 1)); i += 1
        case "--seed" if i + 1 < args.length =>
          seed = args(i + 1).toLong; i += 1
        case "--filter" if i + 1 < args.length =>
          val raw = args(i + 1).trim
          if (raw.nonEmpty) filter = Some(raw)
          i += 1
        case _ =>
      }
      i += 1
    }
    OracleConfig(outDir, seed, filter)
  }

  def matchesFilter(spec: OracleSpec, filter: Option[String]): Boolean = filter match {
    case None => true
    case Some(pat) =>
      val tokens = pat.split(",").map(_.trim.toLowerCase).filter(_.nonEmpty)
      if (tokens.isEmpty) true
      else {
        val cid = spec.caseId.toLowerCase
        val op = spec.op.toLowerCase
        tokens.exists(t => cid.contains(t) || op.contains(t))
      }
  }

  def simConfig(caseId: String): SpinalSimConfig =
    SimConfig
      .workspacePath("out/oracle/sim")
      .workspaceName(caseId)
      .withConfig(SpinalConfig(targetDirectory = s"out/oracle/rtl/$caseId"))

  private def deleteRecursive(p: Path): Unit = {
    if (Files.exists(p)) {
      Files.walkFileTree(p, new java.nio.file.SimpleFileVisitor[Path] {
        override def visitFile(file: Path, attrs: java.nio.file.attribute.BasicFileAttributes): java.nio.file.FileVisitResult = {
          try { Files.deleteIfExists(file) } catch { case _: Throwable => () }
          java.nio.file.FileVisitResult.CONTINUE
        }
        override def postVisitDirectory(dir: Path, exc: java.io.IOException): java.nio.file.FileVisitResult = {
          try { Files.deleteIfExists(dir) } catch { case _: Throwable => () }
          java.nio.file.FileVisitResult.CONTINUE
        }
      })
    }
  }

  /** Reclaim Verilator build/PCH artifacts (~275 MB/case) once JSON trace is written. */
  def cleanupCaseWorkspace(outDir: Path, caseId: String): Unit = {
    deleteRecursive(outDir.resolve("sim").resolve(caseId))
    deleteRecursive(outDir.resolve("rtl").resolve(caseId))
  }

  def encodeSIntBits(v: Int, width: Int): Long = {
    val mask = if (width >= 64) -1L else (1L << width) - 1L
    v.toLong & mask
  }

  def encodeUIntBits(v: Int, width: Int): Long = {
    val mask = if (width >= 64) -1L else (1L << width) - 1L
    v.toLong & mask
  }

  def genSIntValues(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeSIntBits(v, bits))
  }

  def genUIntValues(n: Int, bits: Int, lo: Int, hi: Int, fixed: Seq[Int], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(lo + rng.nextInt(hi - lo + 1))
    vals.take(n).map(v => encodeUIntBits(v, bits))
  }

  def genFloatValues(n: Int, expBits: Int, mantBits: Int, fixed: Seq[Double], scale: Double, rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)((rng.nextDouble() * 2.0 - 1.0) * scale)
    vals.take(n).map(v => encodeFloatBits(expBits, mantBits, v))
  }

  def genFloatFromPool(n: Int, expBits: Int, mantBits: Int, fixed: Seq[Double], pool: Seq[Double], rng: Random): Seq[Long] = {
    val vals = fixed ++ Seq.fill((n - fixed.length) max 0)(pool(rng.nextInt(pool.length)))
    vals.take(n).map(v => encodeFloatBits(expBits, mantBits, v))
  }

  def encodeFloatBits(expBits: Int, mantBits: Int, v: Double): Long =
    MathLUTs.floatEncodeFn(expBits, mantBits, RoundingMode.Rne)(v).toLong

  def writeElem(d: Data, rawBits: Long): Unit = d match {
    case s: SInt =>
      val w = s.getWidth
      val mask = (BigInt(1) << w) - 1
      val u = BigInt(rawBits) & mask
      val signed = if (u.testBit(w - 1)) u - (BigInt(1) << w) else u
      s #= signed
    case u: UInt =>
      val w = u.getWidth
      u #= (BigInt(rawBits) & ((BigInt(1) << w) - 1))
    case f: FloatML =>
      val total = f.expBits + f.mantBits
      f.sign #= ((rawBits >> total) & 1L) != 0
      f.exponent #= (rawBits >> f.mantBits) & ((1L << f.expBits) - 1L)
      f.mantissa #= rawBits & ((1L << f.mantBits) - 1L)
    case other =>
      throw new IllegalArgumentException(s"Unsupported Data element type in OracleHarness: $other")
  }

  def readElem(d: Data): Long = d match {
    case s: SInt =>
      val w = s.getWidth
      (s.toBigInt & ((BigInt(1) << w) - 1)).toLong
    case u: UInt =>
      u.toBigInt.toLong
    case f: FloatML =>
      val signBit = if (f.sign.toBoolean) 1L << (f.expBits + f.mantBits) else 0L
      val expBits = f.exponent.toLong << f.mantBits
      val mantBits = f.mantissa.toLong
      signBit | expBits | mantBits
    case other =>
      throw new IllegalArgumentException(s"Unsupported Data element type in OracleHarness: $other")
  }

  /** Drive tensor beats on falling edges and sample ready on rising edges (race-free). */
  def driveTensor[T <: Data](
    tensor: Tensor[T],
    cd: ClockDomain,
    rawElems: Seq[Long],
    lanes: Int,
    rng: Random
  ): Unit = {
    tensor.stream.valid #= false
    val nBeats = (rawElems.length + lanes - 1) / lanes
    for (b <- 0 until nBeats) {
      while (rng.nextInt(4) == 0) {
        cd.waitFallingEdge()
        tensor.stream.valid #= false
        cd.waitSampling()
      }
      cd.waitFallingEdge()
      for (l <- 0 until lanes) {
        val k = b * lanes + l
        writeElem(tensor.stream.payload(l), if (k < rawElems.length) rawElems(k) else 0L)
      }
      tensor.stream.valid #= true
      cd.waitSampling()
      while (!tensor.stream.ready.toBoolean) {
        cd.waitFallingEdge()
        cd.waitSampling()
      }
    }
    cd.waitFallingEdge()
    tensor.stream.valid #= false
  }

  /** Drive line-by-line padded streams (each row/col padded to ceil(lineLen/lanes)*lanes). */
  def driveLinePaddedTensor[T <: Data](
    tensor: Tensor[T],
    cd: ClockDomain,
    rawElems: Seq[Long],
    lines: Int,
    lineLen: Int,
    lanes: Int,
    rng: Random
  ): Unit = {
    val chunksPerLine = (lineLen + lanes - 1) / lanes
    val padded = for {
      line <- 0 until lines
      c <- 0 until chunksPerLine
      l <- 0 until lanes
    } yield {
      val idxInLine = c * lanes + l
      if (idxInLine < lineLen) rawElems(line * lineLen + idxInLine) else 0L
    }
    driveTensor(tensor, cd, padded, lanes, rng)
  }

  /** Drive random backpressure on falling edges and sample valid&ready on rising edges. */
  def collectTensor[T <: Data](
    tensor: Tensor[T],
    cd: ClockDomain,
    totalElems: Int,
    lanes: Int,
    rng: Random,
    timeoutCycles: Int = 50000
  ): Seq[Long] = {
    val nBeats = (totalElems + lanes - 1) / lanes
    val raw = ArrayBuffer[Long]()
    var cyc = 0
    while (raw.length < nBeats * lanes && cyc < timeoutCycles) {
      cd.waitFallingEdge()
      tensor.stream.ready #= (rng.nextInt(4) != 0)
      cd.waitSampling()
      if (tensor.stream.valid.toBoolean && tensor.stream.ready.toBoolean) {
        for (l <- 0 until lanes) {
          raw += readElem(tensor.stream.payload(l))
        }
      }
      cyc += 1
    }
    cd.waitFallingEdge()
    tensor.stream.ready #= false
    assert(raw.length >= nBeats * lanes, s"Oracle collect timed out: got ${raw.length}/${nBeats * lanes}")
    raw.take(totalElems).toSeq
  }

  private def jsonScalar(v: Any): String = v match {
    case s: String  => "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
    case b: Boolean => if (b) "true" else "false"
    case n: Number  => n.toString
    case seq: Seq[_] => "[" + seq.map(jsonScalar).mkString(", ") + "]"
    case other      => "\"" + other.toString + "\""
  }

  private def jsonTensorMap(entries: Seq[(String, Seq[Int], Seq[Long])]): String = {
    entries.map { case (name, shape, bits) =>
      s"""    "${name}": {
         |      "shape": [${shape.mkString(", ")}],
         |      "bits": [${bits.mkString(", ")}]
         |    }""".stripMargin
    }.mkString(",\n")
  }

  def writeCaseJson(
    outDir: Path,
    caseId: String,
    op: String,
    dtype: String,
    accDtype: String,
    seed: Long,
    params: Map[String, Any],
    inputs: Seq[(String, Seq[Int], Seq[Long])],
    outputs: Seq[(String, Seq[Int], Seq[Long])]
  ): Unit = {
    Files.createDirectories(outDir)
    val paramStr = params.toSeq.sortBy(_._1).map { case (k, v) =>
      s"""    "$k": ${jsonScalar(v)}"""
    }.mkString(",\n")

    val json =
      s"""{
         |  "case_id": "$caseId",
         |  "op": "$op",
         |  "dtype": "$dtype",
         |  "acc_dtype": "$accDtype",
         |  "seed": $seed,
         |  "params": {
         |$paramStr
         |  },
         |  "inputs": {
         |${jsonTensorMap(inputs)}
         |  },
         |  "outputs": {
         |${jsonTensorMap(outputs)}
         |  }
         |}
         |""".stripMargin

    Files.write(outDir.resolve(s"$caseId.json"), json.getBytes(StandardCharsets.UTF_8))
  }
}
