// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

/** Opcode table for the [[GemmFoldedEngine]] instruction ROM. */
object FoldedOpcode {
  val GEMM         = 0
  val VPU_ALU      = 1
  val VPU_SFU      = 2
  val POOL2D       = 3
  val SOFTMAX      = 4
  val LAYERNORM    = 5
  val COMPACT_FLAT = 6
  val DMA_STORE_A  = 7
  val DMA_LOAD_A   = 8
}

/** Elaborated pass descriptor translated into `FoldedHwInstr` inside [[GemmFoldedEngine]]. */
sealed trait FoldedPassDesc

case class GemmPassDesc(
  bank: Int,
  needLoadW: Boolean,
  wIs4Bit: Boolean,
  wDdrOffsetBytes: Int,
  wWords: Int,             // (macN * macK)-element words for SRAM_W
  wDdrBytes: Int,          // aligned weight + bias/scale DDR transfer size in bytes
  curM: Int,
  curN: Int,
  curChunksK: Int,
  curLastMask: Int,
  seedFromAcc: Boolean,
  emitOut: Boolean,
  isLinear: Boolean,
  aBaseWord: Int,
  hIn: Int,
  wIn: Int,
  wOut: Int,
  cChunks: Int,
  wordsPerRow: Int,
  kH: Int,
  kW: Int,
  strideH: Int,
  strideW: Int,
  padTop: Int,
  padLeft: Int,
  yOutStart: Int,
  xOutStart: Int,
  cStart: Int,
  kxStart: Int,
  kyStart: Int,
  kStart: Int,
  dstWriteWord: Int,       // first output word address in SRAM_A
  dstRowStrideWords: Int,  // word stride between consecutive output rows
  curCols: Int,            // active output channels in this tile (curN)
  biasEn: Boolean,
  requantEn: Boolean,
  shift: Int,
  reluEn: Boolean,
  zpOut: Int,
  // Logical layer index and tile bounds for host weight packing
  srcLayerIdx: Int,
  inKReal: Int,
  mStart: Int,
  nStart: Int,
  kChunkOffset: Int
) extends FoldedPassDesc

case class VpuAluPassDesc(
  op: VecAluOp,
  srcABaseWord: Int,
  srcBBaseWord: Int,
  dstBaseWord: Int,
  totalWords: Int,
  totalElems: Int,
  shift: Int
) extends FoldedPassDesc

case class VpuSfuPassDesc(
  func: SfuFunc,
  srcBaseWord: Int,
  dstBaseWord: Int,
  totalWords: Int,
  totalElems: Int
) extends FoldedPassDesc

case class Pool2dPassDesc(
  isAvg: Boolean,
  avgShift: Int,
  srcBaseWord: Int,
  hIn: Int,
  wIn: Int,
  cChunks: Int,
  dstBaseWord: Int,
  hOut: Int,
  wOut: Int,
  kH: Int,
  kW: Int,
  stride: Int
) extends FoldedPassDesc

case class RowNormPassDesc(
  isLayerNorm: Boolean,
  srcBaseWord: Int,
  dstBaseWord: Int,
  numRows: Int,
  rowElems: Int,
  log2Elems: Int,
  paramDdrOffsetBytes: Int, // DDR byte offset for LayerNorm1D gamma/beta beats
  paramBeats: Int,
  srcLayerIdx: Int
) extends FoldedPassDesc

case class CompactFlattenPassDesc(
  srcBaseWord: Int,
  dstBaseWord: Int,
  numPixels: Int,
  channels: Int,
  cChunks: Int
) extends FoldedPassDesc

case class DmaSpillPassDesc(
  isStore: Boolean, // true: SRAM_A -> DDR; false: DDR -> SRAM_A
  sramBaseWord: Int,
  ddrOffsetBytes: Int,
  numWords: Int
) extends FoldedPassDesc
