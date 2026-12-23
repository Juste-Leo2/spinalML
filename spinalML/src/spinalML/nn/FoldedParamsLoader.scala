// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import spinalML.engine.FoldedLayerParams

/**
 * Pure-JDK loader for the flat `params.json` + `weights_raw.bin` format emitted by
 * `spinalML import` (zero external JSON/NPZ libraries required).
 */
object FoldedParamsLoader {

  case class LoadedParams(
    paramsByLayer: Map[Int, FoldedLayerParams],
    inputScale: Double,
    outputScale: Double
  )

  private def extractInt(block: String, key: String, default: Int = 0): Int = {
    val re = s""""$key"\\s*:\\s*(-?\\d+)""".r
    re.findFirstMatchIn(block).map(_.group(1).toInt).getOrElse(default)
  }

  private def extractDouble(block: String, key: String, default: Double = 1.0): Double = {
    val re = s""""$key"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)""".r
    re.findFirstMatchIn(block).map(_.group(1).toDouble).getOrElse(default)
  }

  private def extractString(block: String, key: String): Option[String] = {
    val re = s""""$key"\\s*:\\s*"([^"]+)"""".r
    re.findFirstMatchIn(block).map(_.group(1))
  }

  /** Load `params.json` (resolving `weights_raw` relative to its parent directory). */
  def load(paramsJsonPath: Path): LoadedParams = {
    val text = new String(Files.readAllBytes(paramsJsonPath), StandardCharsets.UTF_8)
    val rawName = extractString(text, "weights_raw").getOrElse(
      throw new IllegalArgumentException(s"Missing 'weights_raw' field in $paramsJsonPath")
    )
    val rawPath = paramsJsonPath.getParent.resolve(rawName)
    val rawBytes = Files.readAllBytes(rawPath)
    val buf = ByteBuffer.wrap(rawBytes).order(ByteOrder.LITTLE_ENDIAN)

    val inScale  = extractDouble(text, "input_scale", 1.0)
    val outScale = extractDouble(text, "output_scale", 1.0)

    val layersSection = {
      val idx = text.indexOf("\"layers\"")
      if (idx >= 0) text.substring(idx) else ""
    }
    val objRe = """\{[^{}]*\}""".r
    val map = objRe.findAllIn(layersSection).map { block =>
      val layerIdx = extractInt(block, "layer_idx", -1)
      require(layerIdx >= 0, s"Invalid layer_idx in $paramsJsonPath: $block")
      val wOff  = extractInt(block, "w_off")
      val wLen  = extractInt(block, "w_len")
      val bOff  = extractInt(block, "b_off")
      val bLen  = extractInt(block, "b_len")
      val mOff  = extractInt(block, "m_off")
      val mLen  = extractInt(block, "m_len")
      val shift = extractInt(block, "shift")
      val zpOut = extractInt(block, "zp_out")

      val wSeq = Array.tabulate(wLen)(i => rawBytes(wOff + i).toInt).toSeq
      val bSeq = Array.tabulate(bLen)(i => buf.getInt(bOff + i * 4)).toSeq
      val mSeq = Array.tabulate(mLen)(i => buf.getInt(mOff + i * 4)).toSeq

      layerIdx -> FoldedLayerParams(
        weightsInt = wSeq,
        biasesInt = bSeq,
        scaleMuls = mSeq,
        shift = shift,
        zpOut = zpOut
      )
    }.toMap

    LoadedParams(map, inScale, outScale)
  }

  /** Export `config.json` + `weights.bin` from an elaborated `Accelerator` and `params.json`. */
  def exportBundleFromFile(
    outDir: Path,
    modelName: String,
    acc: Accelerator[_],
    paramsJsonPath: Path,
    target: String = "tang-primer-20k-ddr3",
    uartBaudrate: Int = 115200
  ): Path = {
    val loaded = load(paramsJsonPath)
    RuntimeArtifact.exportFoldedBundle(
      outDir = outDir,
      modelName = modelName,
      acc = acc,
      paramsByLayer = loaded.paramsByLayer,
      target = target,
      outputScale = loaded.outputScale,
      uartBaudrate = uartBaudrate
    )
  }
}
