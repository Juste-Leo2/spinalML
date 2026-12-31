// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core.log2Up

/**
 * Pure-Scala bit-packing codec for [[FoldedHwInstr]].
 *
 * Allows [[GemmFoldedEngine]] to emit compact synchronous ROM memories (`Mem.readSync`)
 * instead of huge combinational `Vec` mux trees, and prepares Phase-2 DDR3 instruction
 * streaming with zero duplicated encoding logic.
 */
object FoldedInstrCodec {

  case class FieldSpec(name: String, offset: Int, width: Int)

  /** `(mTotW, nTotW, totalChunksW, kTilesW)` derived from the GEMM layers in `plan`. */
  def gemmLoopWidths(plan: FoldedPlan): (Int, Int, Int, Int) = {
    val gemms = plan.passes.collect { case g: GemmPassDesc => g }
    val maxM  = gemms.map(_.mTot).foldLeft(1)(_ max _)
    val maxN  = gemms.map(_.nTot).foldLeft(1)(_ max _)
    val maxTC = gemms.map(_.totalChunks).foldLeft(1)(_ max _)
    val maxKT = gemms.map(_.kTiles).foldLeft(1)(_ max _)
    (log2Up(maxM + 1), log2Up(maxN + 1), log2Up(maxTC + 1), log2Up(maxKT + 1))
  }

  /** Field declaration list matching [[FoldedHwInstr]] LSB-first bundle layout. */
  def fieldSpecs(plan: FoldedPlan): Seq[(String, Int)] = {
    val prof      = plan.hwProfile
    val engineCfg = prof.engineCfg
    val addrCfg   = prof.addrCfg
    val sramAddrW = log2Up(prof.sramAWords max 2)
    val inputBytes = if (plan.inputInDdr) plan.inputWords * ((engineCfg.macK * prof.elemBits) / 8) else 0
    val ddrOffW   = log2Up((plan.totalBlobBytes max plan.totalSpillBytes max inputBytes max 64) + 1)
    val (mTotW, nTotW, totalChunksW, kTilesW) = gemmLoopWidths(plan)

    Seq(
      "opcode"       -> 4,
      "bank"         -> 1,
      "needLoadW"    -> 1,
      "wIs4Bit"      -> 1,
      "wDdrOffset"   -> ddrOffW,

      "mTot"         -> mTotW,
      "nTot"         -> nTotW,
      "totalChunks"  -> totalChunksW,
      "kTiles"       -> kTilesW,
      "curLastMask"  -> engineCfg.macK,
      "isLinear"     -> 1,
      "aBaseWord"    -> sramAddrW,
      "hIn"          -> addrCfg.hInW,
      "wIn"          -> addrCfg.wInW,
      "wOut"         -> addrCfg.wOutW,
      "cChunks"      -> addrCfg.cChunkW,
      "wordsPerRow"  -> addrCfg.rowWordsW,
      "kH"           -> addrCfg.kHW,
      "kW"           -> addrCfg.kWW,
      "strideH"      -> addrCfg.strideHW,
      "strideW"      -> addrCfg.strideWW,
      "padTop"       -> addrCfg.padTW,
      "padLeft"      -> addrCfg.padLW,

      "dstBaseWord"  -> sramAddrW,
      "dstRowStride" -> sramAddrW,
      "biasEn"       -> 1,
      "requantEn"    -> 1,
      "shift"        -> 6,
      "reluEn"       -> 1,
      "zpOut"        -> (prof.elemBits + 2),

      "srcBBaseWord" -> sramAddrW,
      "totalWords"   -> (sramAddrW + 1),
      "vpuSubOp"     -> 4,
      "vpuRows"      -> prof.vecCfg.rowsW,
      "vpuRowElems"  -> prof.vecCfg.rowElemsW,
      "curCols"      -> log2Up(((addrCfg.maxCChunks * engineCfg.macK) max engineCfg.maxTileN max engineCfg.macK) + 1),
      "hOut"         -> addrCfg.hOutW,
      "poolStride"   -> addrCfg.strideHW,
      "paramBeats"   -> prof.vecCfg.rowBeatsW,
      "avgMul"       -> prof.vecCfg.reduceCfg.avgMulW
    )
  }

  def layout(plan: FoldedPlan): Seq[FieldSpec] = {
    var offset = 0
    fieldSpecs(plan).map { case (name, width) =>
      val spec = FieldSpec(name, offset, width)
      offset += width
      spec
    }
  }

  def totalBits(plan: FoldedPlan): Int = fieldSpecs(plan).map(_._2).sum

  /** Encode one [[FoldedPassDesc]] into the packed LSB-first `BigInt` matching `FoldedHwInstr.asBits`. */
  def encodePass(p: FoldedPassDesc, plan: FoldedPlan, fields: Seq[FieldSpec]): BigInt = {
    val prof     = plan.hwProfile
    val macK     = prof.engineCfg.macK
    val vecLanes = prof.engineCfg.vecLanes

    val defaults = scala.collection.mutable.HashMap[String, BigInt](
      "opcode"       -> 0,
      "bank"         -> 0,
      "needLoadW"    -> 0,
      "wIs4Bit"      -> 0,
      "wDdrOffset"   -> 0,
      "mTot"         -> 1,
      "nTot"         -> 1,
      "totalChunks"  -> 1,
      "kTiles"       -> 1,
      "curLastMask"  -> ((1 << macK) - 1),
      "isLinear"     -> 1,
      "aBaseWord"    -> 0,
      "hIn"          -> 1,
      "wIn"          -> 1,
      "wOut"         -> 1,
      "cChunks"      -> 1,
      "wordsPerRow"  -> 1,
      "kH"           -> 1,
      "kW"           -> 1,
      "strideH"      -> 1,
      "strideW"      -> 1,
      "padTop"       -> 0,
      "padLeft"      -> 0,
      "dstBaseWord"  -> 0,
      "dstRowStride" -> 1,
      "biasEn"       -> 0,
      "requantEn"    -> 0,
      "shift"        -> 0,
      "reluEn"       -> 0,
      "zpOut"        -> 0,
      "srcBBaseWord" -> 0,
      "totalWords"   -> 1,
      "vpuSubOp"     -> 0,
      "vpuRows"      -> 1,
      "vpuRowElems"  -> vecLanes,
      "curCols"      -> 1,
      "hOut"         -> 1,
      "poolStride"   -> 1,
      "paramBeats"   -> 1,
      "avgMul"       -> 0
    )

    def b(v: Boolean): BigInt = if (v) BigInt(1) else BigInt(0)

    p match {
      case g: GemmPassDesc =>
        defaults("opcode")       = FoldedOpcode.GEMM
        defaults("bank")         = g.bank
        defaults("needLoadW")    = b(g.needLoadW)
        defaults("wIs4Bit")      = b(g.wIs4Bit)
        defaults("wDdrOffset")   = g.wDdrOffsetBytes
        defaults("mTot")         = g.mTot
        defaults("nTot")         = g.nTot
        defaults("totalChunks")  = g.totalChunks
        defaults("kTiles")       = g.kTiles
        defaults("curLastMask")  = g.tailMask
        defaults("isLinear")     = b(g.isLinear)
        defaults("aBaseWord")    = g.aBaseWord
        defaults("hIn")          = g.hIn
        defaults("wIn")          = g.wIn
        defaults("wOut")         = g.wOut
        defaults("cChunks")      = g.cChunks
        defaults("wordsPerRow")  = g.wordsPerRow
        defaults("kH")           = g.kH
        defaults("kW")           = g.kW
        defaults("strideH")      = g.strideH
        defaults("strideW")      = g.strideW
        defaults("padTop")       = g.padTop
        defaults("padLeft")      = g.padLeft
        defaults("dstBaseWord")  = g.dstBaseWord
        defaults("dstRowStride") = g.dstRowStrideWords
        defaults("biasEn")       = b(g.biasEn)
        defaults("requantEn")    = b(g.requantEn)
        defaults("reluEn")       = b(g.reluEn)
        defaults("zpOut")        = g.zpOut
      case a: VpuAluPassDesc =>
        defaults("opcode")       = FoldedOpcode.VPU_ALU
        defaults("vpuSubOp")     = prof.vecCfg.aluCfg.opIndex(a.op)
        defaults("aBaseWord")    = a.srcABaseWord
        defaults("srcBBaseWord") = a.srcBBaseWord
        defaults("dstBaseWord")  = a.dstBaseWord
        defaults("totalWords")   = a.totalWords
        defaults("shift")        = a.shift
      case s: VpuSfuPassDesc =>
        defaults("opcode")       = FoldedOpcode.VPU_SFU
        defaults("vpuSubOp")     = prof.vecCfg.sfuCfg.funcIndex(s.func)
        defaults("aBaseWord")    = s.srcBaseWord
        defaults("dstBaseWord")  = s.dstBaseWord
        defaults("totalWords")   = s.totalWords
      case pool: Pool2dPassDesc =>
        defaults("opcode")       = FoldedOpcode.POOL2D
        defaults("vpuSubOp")     = if (pool.isAvg) 1 else 0
        defaults("shift")        = pool.avgShift
        defaults("avgMul")       = pool.avgMul
        defaults("aBaseWord")    = pool.srcBaseWord
        defaults("hIn")          = pool.hIn
        defaults("wIn")          = pool.wIn
        defaults("cChunks")      = pool.cChunks
        defaults("wordsPerRow")  = pool.wIn * pool.cChunks
        defaults("dstBaseWord")  = pool.dstBaseWord
        defaults("hOut")         = pool.hOut
        defaults("wOut")         = pool.wOut
        defaults("kH")           = pool.kH
        defaults("kW")           = pool.kW
        defaults("poolStride")   = pool.stride
      case rn: RowNormPassDesc =>
        defaults("opcode")       = if (rn.isLayerNorm) FoldedOpcode.LAYERNORM else FoldedOpcode.SOFTMAX
        defaults("aBaseWord")    = rn.srcBaseWord
        defaults("dstBaseWord")  = rn.dstBaseWord
        defaults("vpuRows")      = rn.numRows
        defaults("vpuRowElems")  = rn.rowElems
        defaults("cChunks")      = (rn.rowElems + macK - 1) / macK
        defaults("shift")        = rn.log2Elems
        defaults("avgMul")       = rn.avgMul
        defaults("wDdrOffset")   = rn.paramDdrOffsetBytes
        defaults("paramBeats")   = rn.paramBeats
      case cf: CompactFlattenPassDesc =>
        defaults("opcode")       = FoldedOpcode.COMPACT_FLAT
        defaults("aBaseWord")    = cf.srcBaseWord
        defaults("dstBaseWord")  = cf.dstBaseWord
        defaults("totalWords")   = cf.numPixels
        defaults("curCols")      = cf.channels
        defaults("cChunks")      = cf.cChunks
      case sp: DmaSpillPassDesc =>
        defaults("opcode")       = if (sp.isStore) FoldedOpcode.DMA_STORE_A else FoldedOpcode.DMA_LOAD_A
        defaults("vpuSubOp")     = b(sp.usePrimaryDdr)
        defaults("aBaseWord")    = sp.sramBaseWord
        defaults("wDdrOffset")   = sp.ddrOffsetBytes
        defaults("totalWords")   = sp.numWords
      case cat: ConcatPassDesc =>
        defaults("opcode")       = FoldedOpcode.CONCAT
        defaults("vpuSubOp")     = if (cat.isChannelAxis) 1 else 0
        defaults("aBaseWord")    = cat.srcABaseWord
        defaults("srcBBaseWord") = cat.srcBBaseWord
        defaults("dstBaseWord")  = cat.dstBaseWord
        defaults("totalWords")   = cat.countA
        defaults("dstRowStride") = cat.countB
        defaults("cChunks")      = cat.cChunksA
        defaults("curCols")      = cat.chA
        defaults("vpuRowElems")  = cat.chB
      case ga: GlobalAvgPassDesc =>
        defaults("opcode")       = FoldedOpcode.GLOBAL_AVG
        defaults("vpuSubOp")     = (if (ga.isFirst) 1 else 0) | (if (ga.isLast) 2 else 0)
        defaults("aBaseWord")    = ga.srcBaseWord
        defaults("srcBBaseWord") = ga.accBaseWord
        defaults("dstBaseWord")  = ga.dstBaseWord
        defaults("totalWords")   = ga.chunkPixels
        defaults("cChunks")      = ga.cChunks
        defaults("shift")        = ga.avgShift
        defaults("avgMul")       = ga.avgMul
    }

    var acc = BigInt(0)
    for (f <- fields) {
      val mask = (BigInt(1) << f.width) - 1
      val raw  = defaults(f.name) & mask
      acc |= (raw << f.offset)
    }
    acc
  }
}
