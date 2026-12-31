// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import spinal.core._
import spinalML.dtypes.FloatML
import spinalML.engine.{EngineMode, FoldedLayerParams}

/**
 * Runtime deployment bundle specification paired with a synthesized bitstream (`<model>.fs`).
 *
 * Produces a minimal `config.json` and pre-packed `weights.bin` compatible with both
 * `Dataflow` and `GemmFolded` backends.
 */
case class RuntimeArtifactSpec(
  modelName: String,
  engine: String,
  target: String,
  bitstreamFile: String,
  weightsFile: String = "model.bin",
  axiDataBits: Int = 128,
  imgBaseAddr: Long = 0x10000L,
  weightBaseAddr: Long = 0x20000L,
  weightBytes: Long = 0L,
  instrOffsetBytes: Long = 0L,
  instrBytes: Long = 0L,
  spillBaseAddr: Long = 0L,
  spillBytes: Long = 0L,
  inputShape: Seq[Int],
  inputDtype: String,
  inputScale: Double = 1.0,
  inputZeroPoint: Int = 0,
  inputBytes: Long,
  outputShape: Seq[Int],
  outputDtype: String,
  outputScale: Double = 1.0,
  outputZeroPoint: Int = 0,
  outputBytes: Long,
  dequantScaleCsr: Option[BigInt] = None,
  uartBaudrate: Int = 115200
)

object RuntimeArtifact {

  def dtypeName(dt: Data): String = dt match {
    case f: FloatML => (f.expBits, f.mantBits) match {
      case (8, 7) => "BF16"
      case (4, 3) => "FP8_E4M3"
      case (5, 2) => "FP8_E5M2"
      case (e, m) => s"FP${1 + e + m}_E${e}M$m"
    }
    case s: SInt => s"I${s.getWidth}"
    case u: UInt => s"U${u.getWidth}"
    case other   => s"B${other.getBitsWidth}"
  }

  private def withElaborationContext[R](body: => R): R = {
    val prev = GlobalData.get
    if (prev == null) GlobalData.reset(SpinalConfig())
    try body finally {
      if (prev == null) GlobalData.set(null)
    }
  }

  private val RegionAlignBytes: Long = 0x10000L // 64 KiB alignment boundary

  /** Ensures `weightBaseAddr` never overlaps `[imgBaseAddr, imgBaseAddr + inputBytes)`. */
  def resolveWeightBaseAddr(
    imgBaseAddr: Long,
    inputBytes: Long,
    preferredWeightBase: Long = 0x20000L
  ): Long = {
    val imgEnd = imgBaseAddr + inputBytes
    if (preferredWeightBase >= imgEnd || preferredWeightBase < imgBaseAddr) preferredWeightBase
    else ((imgEnd + RegionAlignBytes - 1L) / RegionAlignBytes) * RegionAlignBytes
  }

  /** Fails loudly if the packed weight region overlaps the DDR spill region. */
  def validateNoSpillOverlap(weightBaseAddr: Long, weightBytes: Long, spillBaseAddr: Long): Unit = {
    if (spillBaseAddr > 0L) {
      require(
        weightBaseAddr + weightBytes <= spillBaseAddr,
        f"weight region [0x$weightBaseAddr%X..0x${weightBaseAddr + weightBytes}%X) overlaps spillBase 0x$spillBaseAddr%X"
      )
    }
  }

  def fromAccelerator(
    modelName: String,
    acc: Accelerator[_],
    target: String = "tang-primer-20k-ddr3",
    bitstreamFile: Option[String] = None,
    imgBaseAddr: Long = 0x10000L,
    weightBaseAddr: Long = 0x20000L,
    inputScale: Double = 1.0,
    inputZeroPoint: Int = 0,
    outputScale: Double = 1.0,
    outputZeroPoint: Int = 0,
    uartBaudrate: Int = 115200
  ): RuntimeArtifactSpec = withElaborationContext {
    val isFolded   = acc.engineConfig.mode == EngineMode.GemmFolded
    val inDt: Data = acc.globalDataType()
    val outDt: Data = acc.backend.outDataType()
    val inElemB    = (inDt.getBitsWidth + 7) / 8
    val outElemB   = (outDt.getBitsWidth + 7) / 8
    val dscale     = if (!isFolded && acc.initialScaleBits != 0) Some(acc.initialScaleBits) else None
    val inBytes    = acc.inputShape.product.toLong * inElemB.toLong
    val wBytes     = acc.backend.weightBytesFit
    val spillBase  = acc.memory.spillBase.getOrElse(0L)
    val effWBase   = resolveWeightBaseAddr(imgBaseAddr, inBytes, weightBaseAddr)
    validateNoSpillOverlap(effWBase, wBytes, spillBase)

    RuntimeArtifactSpec(
      modelName = modelName,
      engine = if (isFolded) "gemm_folded" else "dataflow",
      target = target,
      bitstreamFile = bitstreamFile.getOrElse(s"$modelName.fs"),
      axiDataBits = acc.axiConfig.dataWidth,
      imgBaseAddr = imgBaseAddr,
      weightBaseAddr = effWBase,
      weightBytes = wBytes,
      instrOffsetBytes = if (isFolded) acc.foldedBackend.plan.instrDdrOffsetBytes.toLong else 0L,
      instrBytes = if (isFolded) acc.foldedBackend.plan.instrBytes.toLong else 0L,
      spillBaseAddr = spillBase,
      spillBytes = acc.backend.spillBytesFit,
      inputShape = acc.inputShape,
      inputDtype = dtypeName(inDt),
      inputScale = inputScale,
      inputZeroPoint = inputZeroPoint,
      inputBytes = inBytes,
      outputShape = acc.backend.outShapeEff,
      outputDtype = dtypeName(outDt),
      outputScale = outputScale,
      outputZeroPoint = outputZeroPoint,
      outputBytes = acc.backend.outShapeEff.product.toLong * outElemB.toLong,
      dequantScaleCsr = dscale,
      uartBaudrate = uartBaudrate
    )
  }

  private def hex32(v: Long): String = f"0x$v%08x"

  def toJson(spec: RuntimeArtifactSpec): String = {
    val dequantVal = spec.dequantScaleCsr.map(v => s""""0x${v.toString(16)}"""").getOrElse("null")
    val inLayout   = if (spec.inputShape.length >= 3) "HWC" else "NC"
    s"""{
       |  "format": "spinalml/v1",
       |  "generator": "spinalML",
       |  "model_name": "${spec.modelName}",
       |  "engine": "${spec.engine}",
       |  "target": "${spec.target}",
       |  "artifacts": {
       |    "bitstream": "${spec.bitstreamFile}",
       |    "model": "${spec.weightsFile}"
       |  },
       |  "memory": {
       |    "axi_data_bits": ${spec.axiDataBits},
       |    "img_base_addr": "${hex32(spec.imgBaseAddr)}",
       |    "weight_base_addr": "${hex32(spec.weightBaseAddr)}",
       |    "weight_bytes": ${spec.weightBytes},
       |    "instr_offset_bytes": ${spec.instrOffsetBytes},
       |    "instr_bytes": ${spec.instrBytes},
       |    "spill_base_addr": "${hex32(spec.spillBaseAddr)}",
       |    "spill_bytes": ${spec.spillBytes}
       |  },
       |  "uart": {
       |    "protocol_version": 1,
       |    "baudrate": ${spec.uartBaudrate}
       |  },
       |  "io": {
       |    "input": {
       |      "shape": [${spec.inputShape.mkString(", ")}],
       |      "layout": "$inLayout",
       |      "dtype": "${spec.inputDtype}",
       |      "scale": ${spec.inputScale},
       |      "zero_point": ${spec.inputZeroPoint},
       |      "bytes": ${spec.inputBytes}
       |    },
       |    "output": {
       |      "shape": [${spec.outputShape.mkString(", ")}],
       |      "dtype": "${spec.outputDtype}",
       |      "scale": ${spec.outputScale},
       |      "zero_point": ${spec.outputZeroPoint},
       |      "bytes": ${spec.outputBytes}
       |    }
       |  },
       |  "csr_init": {
       |    "dequant_scale_0x30": $dequantVal
       |  }
       |}
       |""".stripMargin
  }

  /** Write `config.json` and optional pre-packed `weights.bin` into `outDir`. */
  def writeBundle(
    outDir: Path,
    spec: RuntimeArtifactSpec,
    weightsBlob: Option[Array[Byte]] = None
  ): Path = {
    Files.createDirectories(outDir)
    val cfgPath = outDir.resolve("config.json")
    Files.write(cfgPath, toJson(spec).getBytes(StandardCharsets.UTF_8))
    weightsBlob.foreach { bytes =>
      Files.write(outDir.resolve(spec.weightsFile), bytes)
    }
    cfgPath
  }

  /** Convenience exporter directly from a compiled `Accelerator` + optional `FoldedLayerParams`. */
  def exportFoldedBundle(
    outDir: Path,
    modelName: String,
    acc: Accelerator[_],
    paramsByLayer: Map[Int, FoldedLayerParams],
    target: String = "tang-primer-20k-ddr3",
    outputScale: Double = 1.0,
    uartBaudrate: Int = 115200
  ): Path = {
    require(acc.engineConfig.mode == EngineMode.GemmFolded, "exportFoldedBundle requires EngineMode.GemmFolded")
    val spec  = fromAccelerator(modelName, acc, target = target, outputScale = outputScale, uartBaudrate = uartBaudrate)
    val blob  = acc.foldedBackend.plan.buildWeightBlob(paramsByLayer, acc.axiConfig.dataWidth)
    writeBundle(outDir, spec, Some(blob))
  }
}
