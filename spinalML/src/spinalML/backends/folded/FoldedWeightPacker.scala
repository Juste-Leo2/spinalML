// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinalML.utils.MathLUTs

/**
 * Host-side weight, bias, scale, and LayerNorm parameter serializer matching
 * the DDR burst layout consumed by [[GemmFoldedEngine]].
 */
object FoldedWeightPacker {

  private class ByteWriter(val buf: Array[Byte]) {
    def putByte(off: Int, v: Int): Unit = {
      if (off >= 0 && off < buf.length) buf(off) = (v & 0xFF).toByte
    }
    def putI32LE(off: Int, v: Int): Unit = {
      for (b <- 0 until 4) putByte(off + b, (v >> (b * 8)) & 0xFF)
    }
    def putU16LE(off: Int, v: Int): Unit = {
      putByte(off, v & 0xFF)
      putByte(off + 1, (v >> 8) & 0xFF)
    }
    def orNibble(off: Int, elemIdx: Int, nibVal: Int): Unit = {
      val byteOff = off + (elemIdx / 2)
      val nib     = nibVal & 0xF
      val shifted = if ((elemIdx & 1) == 0) nib else (nib << 4)
      buf(byteOff) = ((buf(byteOff) & 0xFF) | shifted).toByte
    }
  }

  def pack(
    hwProfile: FoldedHwProfile,
    passes: Seq[FoldedPassDesc],
    totalBlobBytes: Int,
    paramsByLayer: Map[Int, FoldedLayerParams],
    axiDataWidth: Int,
    instrSection: Option[(Int, Int, Seq[BigInt])] = None
  ): Array[Byte] = {
    val axiBytes = axiDataWidth / 8
    val blob     = new Array[Byte](totalBlobBytes max axiBytes)
    val writer   = new ByteWriter(blob)

    val seenGemmOffsets = scala.collection.mutable.HashSet[Int]()
    for (pass <- passes) pass match {
      case g: GemmPassDesc =>
        if (seenGemmOffsets.add(g.wDdrOffsetBytes)) {
          val p = paramsByLayer.getOrElse(g.srcLayerIdx, FoldedLayerParams())
          packGemmPass(writer, g, p, hwProfile, axiBytes)
        }
      case rn: RowNormPassDesc if rn.isLayerNorm =>
        val p = paramsByLayer.getOrElse(rn.srcLayerIdx, FoldedLayerParams())
        packLayerNormPass(writer, rn, p, hwProfile, axiBytes)
      case _ =>
    }

    instrSection.foreach { case (offsetBytes, strideBytes, encoded) =>
      packInstructions(writer, offsetBytes, strideBytes, encoded)
    }
    blob
  }

  private def packInstructions(
    writer: ByteWriter,
    offsetBytes: Int,
    strideBytes: Int,
    encoded: Seq[BigInt]
  ): Unit = {
    for ((word, idx) <- encoded.zipWithIndex) {
      val base = offsetBytes + idx * strideBytes
      for (b <- 0 until strideBytes) {
        val byteVal = ((word >> (b * 8)) & BigInt(0xFF)).toInt
        writer.putByte(base + b, byteVal)
      }
    }
  }

  private def encodeFloat(hwProfile: FoldedHwProfile, v: Double): Int =
    MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(v).toInt

  private def getLogicalWeightBits(
    g: GemmPassDesc,
    p: FoldedLayerParams,
    hwProfile: FoldedHwProfile,
    macK: Int,
    outCol: Int,
    nEnd: Int,
    kcGlobal: Int,
    laneK: Int
  ): Int = {
    if (outCol >= nEnd) return 0
    val (kRaw, strideK) = if (g.isLinear) {
      val kIdx = kcGlobal * macK + laneK
      (if (kIdx < g.inKReal) kIdx else -1, g.inKReal)
    } else {
      val tap  = kcGlobal / g.cChunks
      val cc   = kcGlobal % g.cChunks
      val ch   = cc * macK + laneK
      val kIdx = if (ch < g.inKReal && tap < g.kH * g.kW) tap * g.inKReal + ch else -1
      (kIdx, g.kH * g.kW * g.inKReal)
    }
    if (kRaw < 0 || kRaw >= strideK) return 0

    if (hwProfile.isFloat) encodeFloat(hwProfile, p.weightsDouble(outCol * strideK + kRaw))
    else p.weightsInt(outCol * strideK + kRaw)
  }

  private def packGemmPass(
    writer: ByteWriter,
    g: GemmPassDesc,
    p: FoldedLayerParams,
    hwProfile: FoldedHwProfile,
    axiBytes: Int
  ): Unit = {
    val maxTileN     = hwProfile.engineCfg.maxTileN
    val maxTileM     = hwProfile.engineCfg.maxTileM
    val maxChunksK   = hwProfile.engineCfg.maxChunksK
    val macN         = hwProfile.engineCfg.macN
    val macK         = hwProfile.engineCfg.macK
    val wBitsPerElem = if (g.wIs4Bit) 4 else hwProfile.elemBits
    val wordBits     = macN * macK * wBitsPerElem
    require(wordBits % 8 == 0, s"Packed W word bits ($wordBits) must be byte-aligned")
    val wordBytes = wordBits / 8

    var ddrOff = g.wDdrOffsetBytes
    for (nStart <- 0 until g.nTot by maxTileN; kt <- 0 until g.kTiles) {
      val curN       = (g.nTot - nStart) min maxTileN
      val kOff       = kt * maxChunksK
      val curChunks  = (g.totalChunks - kOff) min maxChunksK
      val nGrps      = (curN + macN - 1) / macN
      val wWordsTile = nGrps * curChunks

      var cursor = ddrOff
      for (ng <- 0 until nGrps; kc <- 0 until curChunks) {
        val kcGlobal = kOff + kc
        for (n <- 0 until macN; k <- 0 until macK) {
          val outCol  = nStart + ng * macN + n
          val wVal    = getLogicalWeightBits(g, p, hwProfile, macK, outCol, nStart + curN, kcGlobal, k)
          val elemIdx = n * macK + k
          if (g.wIs4Bit) {
            writer.orNibble(cursor, elemIdx, wVal)
          } else if (hwProfile.elemBits == 8) {
            writer.putByte(cursor + elemIdx, wVal)
          } else {
            writer.putU16LE(cursor + elemIdx * 2, wVal)
          }
        }
        cursor += wordBytes
      }

      val wAlignedBytes  = ((wWordsTile * wordBytes + axiBytes - 1) / axiBytes) * axiBytes
      val bsAlignedBytes = ((curN * 8 + axiBytes - 1) / axiBytes) * axiBytes
      packGemmBiasScale(writer, ddrOff + wAlignedBytes, nStart, curN, p, hwProfile)
      ddrOff += wAlignedBytes + bsAlignedBytes
    }
  }

  private def packGemmBiasScale(
    writer: ByteWriter,
    startOff: Int,
    nStart: Int,
    curN: Int,
    p: FoldedLayerParams,
    hwProfile: FoldedHwProfile
  ): Unit = {
    var cursor = startOff
    for (n <- 0 until curN) {
      val outCol = nStart + n
      val (bVal, sVal) = if (hwProfile.isFloat) {
        val b = if (outCol < p.biasesDouble.length) encodeFloat(hwProfile, p.biasesDouble(outCol)) else 0
        val s =
          if (p.scaleDoubles.length == 1) encodeFloat(hwProfile, p.scaleDoubles.head)
          else if (outCol < p.scaleDoubles.length) encodeFloat(hwProfile, p.scaleDoubles(outCol))
          else encodeFloat(hwProfile, 1.0)
        (b, s)
      } else {
        val b = if (outCol < p.biasesInt.length) p.biasesInt(outCol) else 0
        val s =
          if (p.scaleMuls.length == 1) p.scaleMuls.head
          else if (outCol < p.scaleMuls.length) p.scaleMuls(outCol)
          else 1
        val shiftBits = hwProfile.postQuantCfg.maxShiftBits
        val mulShift  = 32 - shiftBits
        require(hwProfile.postQuantCfg.multBits <= mulShift,
          s"FoldedWeightPacker: multBits=${hwProfile.postQuantCfg.multBits} exceeds $mulShift-bit packed mul32 payload")
        require(p.shift >= 0 && p.shift < (1 << shiftBits),
          s"FoldedWeightPacker: shift=${p.shift} out of [0, ${(1 << shiftBits) - 1}]")
        require(s >= 0 && s < (1 << mulShift),
          s"FoldedWeightPacker: scaleMul=$s exceeds $mulShift-bit unsigned range")
        val packedMul = (s & ((1 << mulShift) - 1)) | ((p.shift & ((1 << shiftBits) - 1)) << mulShift)
        (b, packedMul)
      }
      writer.putI32LE(cursor, bVal)
      writer.putI32LE(cursor + 4, sVal)
      cursor += 8
    }
  }

  private def packLayerNormPass(
    writer: ByteWriter,
    rn: RowNormPassDesc,
    p: FoldedLayerParams,
    hwProfile: FoldedHwProfile,
    axiBytes: Int
  ): Unit = {
    val lanes      = hwProfile.engineCfg.vecLanes
    val elemB      = hwProfile.elemBits / 8
    val halfBytes  = lanes * elemB
    val beatStride = ((2 * halfBytes + axiBytes - 1) / axiBytes) * axiBytes
    val beats      = (rn.rowElems + lanes - 1) / lanes
    var cursor     = rn.paramDdrOffsetBytes

    for (b <- 0 until beats) {
      for (l <- 0 until lanes) {
        val ch   = b * lanes + l
        val gEnc = encodeNormParam(hwProfile, ch, p.gammaDouble, p.gammaInt, defaultFloat = 1.0, defaultInt = 1)
        val bEnc = encodeNormParam(hwProfile, ch, p.betaDouble, p.betaInt, defaultFloat = 0.0, defaultInt = 0)
        if (elemB == 1) {
          writer.putByte(cursor + l, gEnc)
          writer.putByte(cursor + halfBytes + l, bEnc)
        } else {
          writer.putU16LE(cursor + l * 2, gEnc)
          writer.putU16LE(cursor + halfBytes + l * 2, bEnc)
        }
      }
      cursor += beatStride
    }
  }

  private def encodeNormParam(
    hwProfile: FoldedHwProfile,
    ch: Int,
    doubles: Seq[Double],
    ints: Seq[Int],
    defaultFloat: Double,
    defaultInt: Int
  ): Int = {
    if (hwProfile.isFloat) {
      val v = if (ch < doubles.length) doubles(ch) else defaultFloat
      encodeFloat(hwProfile, v)
    } else {
      if (ch < ints.length) ints(ch) else defaultInt
    }
  }
}
