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
  val CONCAT       = 9
  val GLOBAL_AVG   = 10
}

/** Elaborated pass descriptor translated into `FoldedHwInstr` inside [[GemmFoldedEngine]]. */
sealed trait FoldedPassDesc

case class GemmPassDesc(
  bank: Int,
  needLoadW: Boolean,
  wIs4Bit: Boolean,
  wDdrOffsetBytes: Int,
  mTot: Int,
  nTot: Int,
  totalChunks: Int,
  kTiles: Int,
  tailMask: Int,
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
  dstBaseWord: Int,
  dstRowStrideWords: Int,
  biasEn: Boolean,
  requantEn: Boolean,
  reluEn: Boolean,
  zpOut: Int,
  // Logical layer index and input channels for host weight packing
  srcLayerIdx: Int,
  inKReal: Int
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
  stride: Int,
  avgMul: BigInt = BigInt(0)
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
  srcLayerIdx: Int,
  avgMul: BigInt = BigInt(0)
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
  numWords: Int,
  usePrimaryDdr: Boolean = false // false: spillDdrAddr; true: inputDdrAddr (load) / outputDdrAddr (store)
) extends FoldedPassDesc

case class ConcatPassDesc(
  isChannelAxis: Boolean, // false: axis-0 word copy; true: last/channel-axis row interleave
  srcABaseWord: Int,
  srcBBaseWord: Int,
  dstBaseWord: Int,
  countA: Int,            // wordsA (axis 0) or numRows (channel axis)
  countB: Int,            // wordsB (axis 0) or cChunksB (channel axis)
  cChunksA: Int,          // unused (1) for axis 0; cChunksA for channel axis
  chA: Int,               // unused (1) for axis 0; chA for channel axis
  chB: Int                // unused (1) for axis 0; chB for channel axis
) extends FoldedPassDesc

case class GlobalAvgPassDesc(
  srcBaseWord: Int,   // pixel chunk buffer in SRAM_A (chunkPixels * cChunks words)
  accBaseWord: Int,   // int32 partial-sum buffer in SRAM_A (cChunks * macK words)
  dstBaseWord: Int,   // final packed output buffer in SRAM_A (cChunks words, written when isLast)
  chunkPixels: Int,   // number of pixels in this streamed chunk
  cChunks: Int,       // channel chunks per pixel
  isFirst: Boolean,   // zero-initialize accumulators instead of reading from accBaseWord
  isLast: Boolean,    // divide by divisor + saturate + pack into dstBaseWord
  avgShift: Int,
  avgMul: BigInt = BigInt(0)
) extends FoldedPassDesc
