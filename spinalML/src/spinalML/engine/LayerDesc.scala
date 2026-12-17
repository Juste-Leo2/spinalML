// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinalML.RoundingMode
import spinalML.dtypes.{FloatML, I4}
import spinalML.nn._
import spinalML.utils.MathLUTs

/** Per-layer weights, biases, and quantization/scaling parameters consumed by [[FoldedPlanner]]. */
case class FoldedLayerParams(
  weightsInt: Seq[Int] = Seq.empty,          // [outN, K] row-major (Conv2D: [outC, kH*kW*cChunks*macK] or [outC, kH*kW*inC])
  weightsDouble: Seq[Double] = Seq.empty,    // [outN, K] row-major for FloatML engines
  biasesInt: Seq[Int] = Seq.empty,           // [outN]
  biasesDouble: Seq[Double] = Seq.empty,     // [outN]
  scaleMuls: Seq[Int] = Seq.empty,           // [outN] or length-1 broadcast
  scaleDoubles: Seq[Double] = Seq.empty,     // [outN] or length-1 broadcast (Float)
  shift: Int = 0,
  zpOut: Int = 0,
  isW4: Boolean = false,
  gammaDouble: Seq[Double] = Seq.empty,      // LayerNorm1D gamma
  betaDouble: Seq[Double] = Seq.empty,       // LayerNorm1D beta
  gammaInt: Seq[Int] = Seq.empty,
  betaInt: Seq[Int] = Seq.empty
)

/** Elaboration-time hardware sizing & feature profile derived by [[FoldedPlanner]]. */
case class FoldedHwProfile(
  engineCfg: EngineConfig,
  elemBits: Int,
  accBits: Int,
  isFloat: Boolean,
  expBits: Int,
  mantBits: Int,
  wStorageBits: Int,
  sramAWords: Int,
  maxBiasEntries: Int,
  maxRowElems: Int,
  maxRows: Int,
  maxLogWindow: Int,
  addrCfg: AddrGen2DConfig,
  postQuantCfg: PostQuantConfig,
  vecCfg: VectorSfuCoreConfig,
  needW4: Boolean,
  needVpu: Boolean,
  needPool2d: Boolean,
  needCompact: Boolean,
  needSpillDma: Boolean,
  needBiasScaleLoad: Boolean,
  needLnParamLoad: Boolean
)

/** Opcode table for [[GemmFoldedEngine]] instruction ROM. */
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

/** Elaborated pass descriptor stored in ROM / translated into `FoldedInstr` inside [[GemmFoldedEngine]]. */
sealed trait FoldedPassDesc

case class GemmPassDesc(
  bank: Int,
  needLoadW: Boolean,
  wIs4Bit: Boolean,
  wDdrOffsetBytes: Int,
  wWords: Int,             // number of (macN * macK)-element words for SRAM_W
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
  dstWriteWord: Int,       // first output word address for this tile
  dstRowStrideWords: Int,  // stride in words between consecutive output rows
  curCols: Int,            // curN for this tile
  biasEn: Boolean,
  requantEn: Boolean,
  shift: Int,
  reluEn: Boolean,
  zpOut: Int,
  // Host weight packing coordinates (logical source layer index & tile bounds)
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
  paramDdrOffsetBytes: Int, // gamma/beta DDR offset for LayerNorm1D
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

case class FoldedPlan(
  inputShape: Seq[Int],
  inputBaseWord: Int,
  inputWords: Int,
  outputShape: Seq[Int],
  outputBaseWord: Int,
  outputWords: Int,
  hwProfile: FoldedHwProfile,
  passes: Seq[FoldedPassDesc],
  totalBlobBytes: Int
) {
  /** Pack all trained weights, biases, scale multipliers, and LayerNorm parameters into a DDR-ready byte blob. */
  def buildWeightBlob(paramsByLayer: Map[Int, FoldedLayerParams], axiDataWidth: Int): Array[Byte] = {
    val axiBytes = axiDataWidth / 8
    val blob     = new Array[Byte](totalBlobBytes max axiBytes)
    val macN     = hwProfile.engineCfg.macN
    val macK     = hwProfile.engineCfg.macK
    val elemB    = hwProfile.elemBits / 8

    def putByte(off: Int, v: Int): Unit = if (off >= 0 && off < blob.length) blob(off) = (v & 0xFF).toByte
    def putI32LE(off: Int, v: Int): Unit = {
      for (b <- 0 until 4) putByte(off + b, (v >> (b * 8)) & 0xFF)
    }
    def putU16LE(off: Int, v: Int): Unit = {
      putByte(off, v & 0xFF)
      putByte(off + 1, (v >> 8) & 0xFF)
    }

    for (pass <- passes) pass match {
      case g: GemmPassDesc =>
        val p = paramsByLayer.getOrElse(g.srcLayerIdx, FoldedLayerParams())
        val nGrps = (g.curN + macN - 1) / macN
        val wBitsPerElem = if (g.wIs4Bit) 4 else hwProfile.elemBits
        val wordBits = macN * macK * wBitsPerElem
        require(wordBits % 8 == 0, s"Packed W word bits ($wordBits) must be byte-aligned")
        val wordBytes = wordBits / 8

        // Logical K dimension per spatial tap for Conv2D vs flat K for Linear
        val totalLogicalK = if (g.isLinear) g.cChunks * macK else g.kH * g.kW * g.cChunks * macK
        val origChan      = if (g.isLinear) totalLogicalK else (if (p.weightsInt.nonEmpty) p.weightsInt.length / (g.curN max 1) else totalLogicalK)

        // Helper extracting logical weight W[outCol, kLogical] (padded to 0 if outside logical dims)
        def getLogicalWBits(outCol: Int, kcGlobal: Int, laneK: Int): Int = {
          if (outCol >= g.nStart + g.curN) return 0
          val (kRaw, strideK) = if (g.isLinear) {
            val kIdx = kcGlobal * macK + laneK
            (if (kIdx < g.inKReal) kIdx else -1, g.inKReal)
          } else {
            val tap = kcGlobal / g.cChunks
            val cc  = kcGlobal % g.cChunks
            val ch  = cc * macK + laneK
            val kIdx = if (ch < g.inKReal && tap < g.kH * g.kW) tap * g.inKReal + ch else -1
            (kIdx, g.kH * g.kW * g.inKReal)
          }
          if (kRaw < 0 || kRaw >= strideK) return 0

          if (hwProfile.isFloat) {
            val v = p.weightsDouble(outCol * strideK + kRaw)
            MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(v).toInt
          } else {
            p.weightsInt(outCol * strideK + kRaw)
          }
        }

        // Write weight words in (nGrp * curChunksK + kc) order
        var cursor = g.wDdrOffsetBytes
        for (ng <- 0 until nGrps; kc <- 0 until g.curChunksK) {
          val kcGlobal = g.kChunkOffset + kc
          for (n <- 0 until macN; k <- 0 until macK) {
            val outCol  = g.nStart + ng * macN + n
            val wVal    = getLogicalWBits(outCol, kcGlobal, k)
            val elemIdx = n * macK + k
            if (g.wIs4Bit) {
              val byteOff = cursor + (elemIdx / 2)
              val nib     = wVal & 0xF
              val shifted = if ((elemIdx & 1) == 0) nib else (nib << 4)
              blob(byteOff) = ((blob(byteOff) & 0xFF) | shifted).toByte
            } else if (hwProfile.elemBits == 8) {
              putByte(cursor + elemIdx, wVal & 0xFF)
            } else {
              putU16LE(cursor + elemIdx * 2, wVal & 0xFFFF)
            }
          }
          cursor += wordBytes
        }

        // Pad weight block up to axiBytes, then append per-channel (bias, scale) entries for this N tile
        val wRawBytes     = g.wWords * wordBytes
        val wAlignedBytes = ((wRawBytes + axiBytes - 1) / axiBytes) * axiBytes
        var bsCursor      = g.wDdrOffsetBytes + wAlignedBytes
        for (n <- 0 until g.curN) {
          val outCol = g.nStart + n
          if (hwProfile.isFloat) {
            val bVal = if (outCol < p.biasesDouble.length)
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(p.biasesDouble(outCol)).toInt else 0
            val sVal = if (p.scaleDoubles.length == 1)
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(p.scaleDoubles.head).toInt
            else if (outCol < p.scaleDoubles.length)
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(p.scaleDoubles(outCol)).toInt
            else
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(1.0).toInt
            putI32LE(bsCursor, bVal)
            putI32LE(bsCursor + 4, sVal)
          } else {
            val bVal = if (outCol < p.biasesInt.length) p.biasesInt(outCol) else 0
            val sVal = if (p.scaleMuls.length == 1) p.scaleMuls.head
            else if (outCol < p.scaleMuls.length) p.scaleMuls(outCol)
            else 1
            putI32LE(bsCursor, bVal)
            putI32LE(bsCursor + 4, sVal)
          }
          bsCursor += 8
        }

      case rn: RowNormPassDesc if rn.isLayerNorm =>
        val p       = paramsByLayer.getOrElse(rn.srcLayerIdx, FoldedLayerParams())
        var cursor  = rn.paramDdrOffsetBytes
        val beats   = (rn.rowElems + hwProfile.engineCfg.vecLanes - 1) / hwProfile.engineCfg.vecLanes
        for (b <- 0 until beats) {
          // Beat layout: [gamma vecLanes elems | beta vecLanes elems] padded to axiBytes (actually packed sequentially: all gamma beats, then all beta beats or interleaved)
          // Interleaved per beat: gamma(0..vecLanes-1), beta(0..vecLanes-1)
          for (l <- 0 until hwProfile.engineCfg.vecLanes) {
            val ch = b * hwProfile.engineCfg.vecLanes + l
            val gEnc = if (hwProfile.isFloat) {
              val gv = if (ch < p.gammaDouble.length) p.gammaDouble(ch) else 1.0
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(gv).toInt
            } else {
              if (ch < p.gammaInt.length) p.gammaInt(ch) else 1
            }
            if (elemB == 1) putByte(cursor + l, gEnc) else putU16LE(cursor + l * 2, gEnc)
          }
          val halfBytes = hwProfile.engineCfg.vecLanes * elemB
          for (l <- 0 until hwProfile.engineCfg.vecLanes) {
            val ch = b * hwProfile.engineCfg.vecLanes + l
            val bEnc = if (hwProfile.isFloat) {
              val bv = if (ch < p.betaDouble.length) p.betaDouble(ch) else 0.0
              MathLUTs.floatEncodeFn(hwProfile.expBits, hwProfile.mantBits, hwProfile.engineCfg.rounding)(bv).toInt
            } else {
              if (ch < p.betaInt.length) p.betaInt(ch) else 0
            }
            if (elemB == 1) putByte(cursor + halfBytes + l, bEnc) else putU16LE(cursor + halfBytes + l * 2, bEnc)
          }
          cursor += (((2 * halfBytes + axiBytes - 1) / axiBytes) * axiBytes)
        }

      case _ =>
    }
    blob
  }
}

/**
 * Elaboration-time planner compiling declarative `Seq[LayerSpec]` + `EngineConfig`
 * into tiled, memory-allocated [[FoldedPlan]] instructions.
 */
object FoldedPlanner {

  private def alignUp(v: Int, align: Int): Int = ((v + align - 1) / align) * align

  /** Simple first-fit / spill-aware allocator for hot activation slots in `SRAM_A`. */
  private class SramArena(totalWords: Int) {
    private case class Block(start: Int, words: Int, nodeId: Int, var lastUseLayer: Int, var spilledDdrBytes: Int = -1)
    private val live = scala.collection.mutable.ArrayBuffer[Block]()

    def findFree(words: Int): Option[Int] = {
      val sorted = live.sortBy(_.start)
      var cursor = 0
      for (b <- sorted) {
        if (b.start - cursor >= words) return Some(cursor)
        cursor = cursor max (b.start + b.words)
      }
      if (totalWords - cursor >= words) Some(cursor) else None
    }

    def releaseDead(currentLayerIdx: Int): Unit = {
      live --= live.filter(_.lastUseLayer < currentLayerIdx)
    }

    def allocOrSpill(
      words: Int,
      nodeId: Int,
      lastUseLayer: Int,
      protectedNodes: Set[Int],
      emitSpill: (Int, Int) => Int // (sramBase, words) => ddrByteOffset
    ): Int = {
      findFree(words) match {
        case Some(addr) =>
          live += Block(addr, words, nodeId, lastUseLayer)
          addr
        case None =>
          // Evict cold live blocks until contiguous space opens
          var freed = false
          while (!freed) {
            val victimOpt = live.filterNot(b => protectedNodes.contains(b.nodeId)).sortBy(-_.lastUseLayer).headOption
            val victim = victimOpt.getOrElse(
              throw new IllegalStateException(
                s"SRAM_A budget ($totalWords words) too small to hold active tensor ($words words) alongside protected dependencies"))
            val ddrOff = emitSpill(victim.start, victim.words)
            victim.spilledDdrBytes = ddrOff
            live -= victim
            freed = findFree(words).isDefined
          }
          val addr = findFree(words).get
          live += Block(addr, words, nodeId, lastUseLayer)
          addr
      }
    }

    def ensureLoaded(
      nodeId: Int,
      words: Int,
      protectedNodes: Set[Int],
      emitSpill: (Int, Int) => Int,
      emitReload: (Int, Int, Int) => Unit // (sramBase, ddrByteOff, words)
    ): Int = {
      live.find(_.nodeId == nodeId) match {
        case Some(b) => b.start
        case None =>
          throw new IllegalStateException(s"Spilled node $nodeId reload tracking lookup missing")
      }
    }
  }

  def plan[T <: Data](
    dataType: HardType[T],
    inputShape: Seq[Int],
    modelSpec: Seq[LayerSpec],
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    axiDataWidth: Int,
    accBits: Int = 32,
    logBase: Double = Math.E
  ): FoldedPlan = {
    require(engineCfg.mode == EngineMode.GemmFolded, "FoldedPlanner requires EngineMode.GemmFolded")

    val prevGlobal = GlobalData.get
    if (prevGlobal == null) {
      GlobalData.reset(SpinalConfig())
    }
    try {
      planImpl(dataType, inputShape, modelSpec, paramsByLayer, engineCfg, axiDataWidth, accBits, logBase)
    } finally {
      if (prevGlobal == null) {
        GlobalData.set(null)
      }
    }
  }

  private def planImpl[T <: Data](
    dataType: HardType[T],
    inputShape: Seq[Int],
    modelSpec: Seq[LayerSpec],
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    axiDataWidth: Int,
    accBits: Int,
    logBase: Double
  ): FoldedPlan = {

    val dt       = dataType()
    val isFloat  = dt.isInstanceOf[FloatML]
    val (expBits, mantBits) = if (isFloat) {
      val f = dt.asInstanceOf[FloatML]; (f.expBits, f.mantBits)
    } else (0, 0)
    val elemBits = dt.getBitsWidth
    val macN     = engineCfg.macN
    val macK     = engineCfg.macK
    val vecLanes = engineCfg.vecLanes
    val axiBytes = axiDataWidth / 8
    val wordBytes = (macK * elemBits) / 8
    require((macK * elemBits) % 8 == 0, s"macK=$macK * elemBits=$elemBits must be byte-aligned")

    // Pass 1: Shape inference & liveness across DAG/sequential spec
    val nodeShapes   = scala.collection.mutable.ArrayBuffer[Seq[Int]](inputShape)
    val nodeLastUse  = scala.collection.mutable.HashMap[Int, Int](0 -> 0).withDefaultValue(0)
    for ((spec, idx) <- modelSpec.zipWithIndex) {
      val nodeIdx = idx + 1
      val inShape = spec match {
        case a: Add =>
          nodeLastUse(a.a) = nodeLastUse(a.a) max idx
          nodeLastUse(a.b) = nodeLastUse(a.b) max idx
          nodeShapes(a.a)
        case _ =>
          nodeLastUse(idx) = nodeLastUse(idx) max idx
          spec.getOutShape(nodeShapes(idx))
      }
      val outShape = spec match {
        case a: Add => nodeShapes(a.a)
        case _      => spec.getOutShape(nodeShapes(idx))
      }
      nodeShapes += outShape
      nodeLastUse(nodeIdx) = nodeIdx
    }

    def shapeToSramWords(sh: Seq[Int]): Int = sh.length match {
      case 3 => sh(0) * sh(1) * ((sh(2) + macK - 1) / macK)
      case 2 => sh(0) * ((sh(1) + macK - 1) / macK)
      case _ => (sh.product + macK - 1) / macK
    }

    // Reserve at least max of input, output, or budget (divided by wordBytes)
    val budgetWords = (engineCfg.onChipSramBudgetBytes * 2 / 3) / wordBytes // reserve ~1/3 budget for SRAM_W & SFU
    val maxSingleTensorWords = nodeShapes.map(shapeToSramWords).max max 16
    val sramAWords = budgetWords max (maxSingleTensorWords * 2)

    // Pre-scan hardware profile features (prunes unused ops to 0 LUTs)
    val aluOps      = scala.collection.mutable.Set[VecAluOp]()
    val sfuFuncs    = scala.collection.mutable.Set[SfuFunc]()
    val reduceOps   = scala.collection.mutable.Set[ReduceOpKind]()
    var enSoftmax   = false
    var enLayerNorm = false
    var needW4      = false
    var anyW8       = false
    var needPool2d  = false
    var needCompact = false
    var needBias    = false
    var needRequant = false
    var needRelu    = false
    var maxBias     = engineCfg.maxTileN
    var maxHIn      = inputShape.headOption.getOrElse(1)
    var maxWIn      = if (inputShape.length >= 2) inputShape(1) else 1
    var maxHOut     = maxHIn
    var maxWOut     = maxWIn
    var maxCChunks  = 4
    var maxKH       = 1
    var maxKW       = 1
    var maxRowElems = vecLanes
    var maxRows     = 1

    for ((spec, idx) <- modelSpec.zipWithIndex) {
      val shIn = nodeShapes(idx)
      val shOut = nodeShapes(idx + 1)
      if (shIn.length >= 2) {
        maxHIn = maxHIn max shIn(0); maxWIn = maxWIn max shIn(1)
      }
      if (shOut.length >= 2) {
        maxHOut = maxHOut max shOut(0); maxWOut = maxWOut max shOut(1)
      }
      spec match {
        case c: Conv2D =>
          maxCChunks = maxCChunks max ((c.inChannels + macK - 1) / macK) max ((c.outChannels + macK - 1) / macK)
          maxKH = maxKH max c.kernelSize; maxKW = maxKW max c.kernelSize
          val p = paramsByLayer.getOrElse(idx, FoldedLayerParams())
          val w4 = c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
          if (w4) needW4 = true else anyW8 = true
          if (p.biasesInt.nonEmpty || p.biasesDouble.nonEmpty) needBias = true
          if (!isFloat) needRequant = true
          maxBias = maxBias max (c.outChannels min engineCfg.maxTileN)
        case c: Conv1D =>
          maxCChunks = maxCChunks max ((c.inChannels + macK - 1) / macK) max ((c.outChannels + macK - 1) / macK)
          maxKW = maxKW max c.kernelSize
          val p = paramsByLayer.getOrElse(idx, FoldedLayerParams())
          val w4 = c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
          if (w4) needW4 = true else anyW8 = true
          if (p.biasesInt.nonEmpty || p.biasesDouble.nonEmpty) needBias = true
          if (!isFloat) needRequant = true
        case l: Linear =>
          maxCChunks = maxCChunks max ((l.inFeatures + macK - 1) / macK) max ((l.outFeatures + macK - 1) / macK)
          val p = paramsByLayer.getOrElse(idx, FoldedLayerParams())
          val w4 = l.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
          if (w4) needW4 = true else anyW8 = true
          if (p.biasesInt.nonEmpty || p.biasesDouble.nonEmpty) needBias = true
          if (!isFloat) needRequant = true
        case _: ReLU        => needRelu = true; aluOps += VecAluOp.Relu; maxRowElems = maxRowElems max macK; maxRows = maxRows max shapeToSramWords(shOut)
        case _: LeakyReLU   => aluOps += VecAluOp.LeakyRelu; maxRowElems = maxRowElems max macK; maxRows = maxRows max shapeToSramWords(shOut)
        case _: Add         => aluOps += VecAluOp.Add; maxRowElems = maxRowElems max macK; maxRows = maxRows max shapeToSramWords(shOut)
        case _: Requantize  => needRequant = true
        case p: MaxPool2D   => needPool2d = true; reduceOps += ReduceOpKind.Max; maxKH = maxKH max p.poolSize; maxKW = maxKW max p.poolSize; maxRowElems = maxRowElems max alignUp(p.poolSize * p.poolSize * vecLanes, vecLanes)
        case p: AvgPool2D   => needPool2d = true; reduceOps += ReduceOpKind.Sum; maxKH = maxKH max p.poolSize; maxKW = maxKW max p.poolSize; maxRowElems = maxRowElems max alignUp(p.poolSize * p.poolSize * vecLanes, vecLanes)
        case p: MaxPool1D   => needPool2d = true; reduceOps += ReduceOpKind.Max; maxKW = maxKW max p.poolSize; maxRowElems = maxRowElems max alignUp(p.poolSize * vecLanes, vecLanes)
        case p: AvgPool1D   => needPool2d = true; reduceOps += ReduceOpKind.Sum; maxKW = maxKW max p.poolSize; maxRowElems = maxRowElems max alignUp(p.poolSize * vecLanes, vecLanes)
        case _: Sigmoid     => sfuFuncs += SfuFunc.Sigmoid; maxRowElems = maxRowElems max macK; maxRows = maxRows max shapeToSramWords(shOut)
        case _: Tanh        => sfuFuncs += SfuFunc.Tanh; maxRowElems = maxRowElems max macK; maxRows = maxRows max shapeToSramWords(shOut)
        case _: Softmax     =>
          enSoftmax = true; aluOps ++= Seq(VecAluOp.Sub, VecAluOp.Mul); sfuFuncs ++= Seq(SfuFunc.Exp, SfuFunc.Reciprocal)
          reduceOps ++= Seq(ReduceOpKind.Max, ReduceOpKind.Sum)
          val elems = shIn.last
          maxRowElems = maxRowElems max alignUp(elems, vecLanes)
          maxRows = maxRows max (shIn.dropRight(1).product max 1)
        case l: LayerNorm1D =>
          enLayerNorm = true; aluOps ++= Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd)
          sfuFuncs += SfuFunc.Rsqrt; reduceOps += ReduceOpKind.Sum
          maxRowElems = maxRowElems max alignUp(l.features, vecLanes)
          maxRows = maxRows max (shIn.dropRight(1).product max 1)
        case _ =>
      }
    }

    val passes = scala.collection.mutable.ArrayBuffer[FoldedPassDesc]()
    val nodeWordAddrs = scala.collection.mutable.HashMap[Int, Int]()
    val spilledDdrInfo = scala.collection.mutable.HashMap[Int, (Int, Int)]() // nodeId -> (ddrByteOff, words)
    var ddrCursor = 0
    var spillUsed = false

    val arena = new SramArena(sramAWords)
    val inWords = shapeToSramWords(inputShape)
    val inAddr = arena.allocOrSpill(inWords, nodeId = 0, lastUseLayer = nodeLastUse(0), Set.empty, (_, _) => 0)
    nodeWordAddrs(0) = inAddr

    def allocSpillSlot(words: Int): Int = {
      spillUsed = true
      val off = ddrCursor
      ddrCursor += alignUp(words * wordBytes, axiBytes)
      off
    }

    var wBankCursor = 0
    var idx = 0
    while (idx < modelSpec.length) {
      val spec = modelSpec(idx)
      val outNodeId = idx + 1
      val inShape = nodeShapes(idx)
      val outShape = nodeShapes(outNodeId)

      spec match {
        case f: Flatten =>
          // Zero-copy if 1D/2D or channel count is already a multiple of macK; otherwise compact into dense flat buffer
          val inBase = nodeWordAddrs(idx)
          if (inShape.length == 3 && (inShape(0) * inShape(1) > 1) && (inShape(2) % macK != 0)) {
            needCompact = true
            val dstW = shapeToSramWords(outShape)
            val dstAddr = arena.allocOrSpill(dstW, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
              val off = allocSpillSlot(w)
              passes += DmaSpillPassDesc(isStore = true, s, off, w)
              off
            })
            passes += CompactFlattenPassDesc(inBase, dstAddr, numPixels = inShape(0) * inShape(1),
              channels = inShape(2), cChunks = (inShape(2) + macK - 1) / macK)
            nodeWordAddrs(outNodeId) = dstAddr
          } else {
            nodeWordAddrs(outNodeId) = inBase
          }
          arena.releaseDead(idx)
          idx += 1

        case _: ReLU if idx > 0 && (modelSpec(idx - 1).isInstanceOf[Conv2D] || modelSpec(idx - 1).isInstanceOf[Conv1D] || modelSpec(idx - 1).isInstanceOf[Linear]) =>
          // Standalone ReLU already fused when looked ahead below; handle standalone fallback if preceded by non-GEMM
          val inBase = nodeWordAddrs(idx)
          val words = shapeToSramWords(outShape)
          val dstAddr = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += VpuAluPassDesc(VecAluOp.Relu, inBase, inBase, dstAddr, words, outShape.product, 0)
          nodeWordAddrs(outNodeId) = dstAddr
          arena.releaseDead(idx)
          idx += 1

        case gSpec @ (_: Conv2D | _: Conv1D | _: Linear) =>
          val p = paramsByLayer.getOrElse(idx, FoldedLayerParams())
          // Look ahead for fuseable ReLU() immediately after this GEMM
          val fuseRelu = (idx + 1 < modelSpec.length) && modelSpec(idx + 1).isInstanceOf[ReLU]
          val effOutNodeId = if (fuseRelu) idx + 2 else outNodeId
          val effLastUse = nodeLastUse(effOutNodeId)

          val (isLinear, mTot, nTot, hIn, wIn, hOut, wOut, inC, kH, kW) = gSpec match {
            case c: Conv2D =>
              val ho = c.getOutShape(inShape)(0); val wo = c.getOutShape(inShape)(1)
              (false, ho * wo, c.outChannels, inShape(0), inShape(1), ho, wo, c.inChannels, c.kernelSize, c.kernelSize)
            case c: Conv1D =>
              val lo = c.getOutShape(inShape)(0)
              (false, lo, c.outChannels, 1, inShape(0), 1, lo, c.inChannels, 1, c.kernelSize)
            case l: Linear =>
              val rows = if (inShape.length >= 2) inShape.dropRight(1).product else 1
              (true, rows, l.outFeatures, 1, 1, 1, 1, l.inFeatures, 1, 1)
          }

          val cChunks = (inC + macK - 1) / macK
          val totalChunksK = kH * kW * cChunks
          val dstRowWords = (nTot + macK - 1) / macK
          val dstTotalWords = mTot * dstRowWords
          val inBase = nodeWordAddrs(idx)

          val dstBase = arena.allocOrSpill(dstTotalWords, effOutNodeId, effLastUse, Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })

          val wIs4Bit = gSpec match {
            case c: Conv2D => c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
            case c: Conv1D => c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
            case l: Linear => l.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
          }
          val wBitsPerElem = if (wIs4Bit) 4 else elemBits
          val wWordBytes = (macN * macK * wBitsPerElem) / 8

          val maxTileM = engineCfg.maxTileM
          val maxTileN = engineCfg.maxTileN
          val maxChunksK = engineCfg.maxChunksK
          val kTiles = (totalChunksK + maxChunksK - 1) / maxChunksK
          val remK = if (isLinear) inC % macK else inC % macK
          val fullMask = (1 << macK) - 1
          val tailMask = if (remK == 0) fullMask else (1 << remK) - 1

          val biasEn = p.biasesInt.nonEmpty || p.biasesDouble.nonEmpty
          val requantEn = !isFloat

          var nStart = 0
          while (nStart < nTot) {
            val curN = (nTot - nStart) min maxTileN
            var mStart = 0
            while (mStart < mTot) {
              val curM = (mTot - mStart) min maxTileM
              val yStart = if (isLinear) 0 else mStart / wOut
              val xStart = if (isLinear) 0 else mStart % wOut
              var kt = 0
              while (kt < kTiles) {
                val kOff = kt * maxChunksK
                val curChunks = (totalChunksK - kOff) min maxChunksK
                val lastKt = (kt == kTiles - 1)
                val mask = if (isLinear && lastKt) tailMask else fullMask

                val (cS, kxS, kyS) = if (isLinear) (kOff, 0, 0) else {
                  val tapOff = kOff / cChunks
                  (kOff % cChunks, tapOff % kW, tapOff / kW)
                }

                val nGrpsTile = (curN + macN - 1) / macN
                val wWordsTile = nGrpsTile * curChunks
                val wDdrOff = ddrCursor
                val wAlignB = alignUp(wWordsTile * wWordBytes, axiBytes)
                val bsAlignB = alignUp(curN * 8, axiBytes)
                val wTotalB = wAlignB + bsAlignB
                ddrCursor += wTotalB

                val bank = wBankCursor & 1
                wBankCursor += 1

                passes += GemmPassDesc(
                  bank = bank,
                  needLoadW = true,
                  wIs4Bit = wIs4Bit,
                  wDdrOffsetBytes = wDdrOff,
                  wWords = wWordsTile,
                  wDdrBytes = wTotalB,
                  curM = curM,
                  curN = curN,
                  curChunksK = curChunks,
                  curLastMask = mask,
                  seedFromAcc = (kt > 0),
                  emitOut = lastKt,
                  isLinear = isLinear,
                  aBaseWord = if (isLinear) inBase + mStart * cChunks else inBase,
                  hIn = hIn,
                  wIn = wIn,
                  wOut = wOut,
                  cChunks = cChunks,
                  wordsPerRow = wIn * cChunks,
                  kH = kH,
                  kW = kW,
                  strideH = 1,
                  strideW = 1,
                  padTop = 0,
                  padLeft = 0,
                  yOutStart = yStart,
                  xOutStart = xStart,
                  cStart = cS,
                  kxStart = kxS,
                  kyStart = kyS,
                  kStart = kOff,
                  dstWriteWord = dstBase + mStart * dstRowWords + (nStart / macK),
                  dstRowStrideWords = dstRowWords,
                  curCols = curN,
                  biasEn = biasEn,
                  requantEn = requantEn,
                  shift = p.shift,
                  reluEn = fuseRelu,
                  zpOut = p.zpOut,
                  srcLayerIdx = idx,
                  inKReal = inC,
                  mStart = mStart,
                  nStart = nStart,
                  kChunkOffset = kOff
                )
                kt += 1
              }
              mStart += curM
            }
            nStart += curN
          }

          nodeWordAddrs(outNodeId) = dstBase
          if (fuseRelu) {
            nodeWordAddrs(idx + 2) = dstBase
            arena.releaseDead(idx + 1)
            idx += 2
          } else {
            arena.releaseDead(idx)
            idx += 1
          }

        case mp: MaxPool2D =>
          val ho = outShape(0); val wo = outShape(1); val ch = if (outShape.length == 3) outShape(2) else 1
          val cc = (ch + macK - 1) / macK
          val inB = nodeWordAddrs(idx)
          val dstW = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(dstW, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += Pool2dPassDesc(isAvg = false, avgShift = 0, srcBaseWord = inB, hIn = inShape(0), wIn = inShape(1),
            cChunks = cc, dstBaseWord = dstB, hOut = ho, wOut = wo, kH = mp.poolSize, kW = mp.poolSize, stride = mp.stride)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case ap: AvgPool2D =>
          val ho = outShape(0); val wo = outShape(1); val ch = if (outShape.length == 3) outShape(2) else 1
          val cc = (ch + macK - 1) / macK
          val inB = nodeWordAddrs(idx)
          val dstW = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(dstW, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += Pool2dPassDesc(isAvg = true, avgShift = log2Up(ap.poolSize * ap.poolSize), srcBaseWord = inB,
            hIn = inShape(0), wIn = inShape(1), cChunks = cc, dstBaseWord = dstB, hOut = ho, wOut = wo,
            kH = ap.poolSize, kW = ap.poolSize, stride = ap.stride)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case mp: MaxPool1D =>
          val lo = outShape(0); val ch = outShape(1)
          val cc = (ch + macK - 1) / macK
          val inB = nodeWordAddrs(idx)
          val dstW = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(dstW, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += Pool2dPassDesc(isAvg = false, avgShift = 0, srcBaseWord = inB, hIn = 1, wIn = inShape(0),
            cChunks = cc, dstBaseWord = dstB, hOut = 1, wOut = lo, kH = 1, kW = mp.poolSize, stride = mp.stride)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case ap: AvgPool1D =>
          val lo = outShape(0); val ch = outShape(1)
          val cc = (ch + macK - 1) / macK
          val inB = nodeWordAddrs(idx)
          val dstW = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(dstW, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += Pool2dPassDesc(isAvg = true, avgShift = log2Up(ap.poolSize), srcBaseWord = inB,
            hIn = 1, wIn = inShape(0), cChunks = cc, dstBaseWord = dstB, hOut = 1, wOut = lo,
            kH = 1, kW = ap.poolSize, stride = ap.stride)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case a: Add =>
          val addrA = nodeWordAddrs(a.a)
          val addrB = nodeWordAddrs(a.b)
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(a.a, a.b), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += VpuAluPassDesc(VecAluOp.Add, addrA, addrB, dstB, words, outShape.product, 0)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case lr: LeakyReLU =>
          val inB = nodeWordAddrs(idx)
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += VpuAluPassDesc(VecAluOp.LeakyRelu, inB, inB, dstB, words, outShape.product, lr.shift)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case _: ReLU =>
          val inB = nodeWordAddrs(idx)
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += VpuAluPassDesc(VecAluOp.Relu, inB, inB, dstB, words, outShape.product, 0)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case _: Sigmoid | _: Tanh =>
          val fn = if (spec.isInstanceOf[Sigmoid]) SfuFunc.Sigmoid else SfuFunc.Tanh
          val inB = nodeWordAddrs(idx)
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += VpuSfuPassDesc(fn, inB, dstB, words, outShape.product)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case _: Softmax =>
          val inB = nodeWordAddrs(idx)
          val rows = if (inShape.length >= 2) inShape.dropRight(1).product else 1
          val cols = inShape.last
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          passes += RowNormPassDesc(isLayerNorm = false, inB, dstB, rows, cols, log2Up(cols), 0, 0, idx)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case ln: LayerNorm1D =>
          val inB = nodeWordAddrs(idx)
          val rows = if (inShape.length >= 2) inShape.dropRight(1).product else 1
          val cols = ln.features
          val words = shapeToSramWords(outShape)
          val dstB = arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), Set(idx), (s, w) => {
            val off = allocSpillSlot(w); passes += DmaSpillPassDesc(isStore = true, s, off, w); off
          })
          val paramBeats = (cols + vecLanes - 1) / vecLanes
          val beatBytes = alignUp(2 * vecLanes * (elemBits / 8), axiBytes)
          val paramOff = ddrCursor
          ddrCursor += paramBeats * beatBytes
          passes += RowNormPassDesc(isLayerNorm = true, inB, dstB, rows, cols, log2Up(cols), paramOff, paramBeats, idx)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
          idx += 1

        case other =>
          throw new IllegalArgumentException(s"FoldedPlanner: unsupported LayerSpec ${other.getClass.getSimpleName}")
      }
    }

    val lastNodeId = modelSpec.length
    val outBase    = nodeWordAddrs(lastNodeId)
    val outWords   = shapeToSramWords(nodeShapes.last)

    val effAluOps = if (aluOps.nonEmpty) aluOps.toSeq else Seq(VecAluOp.Add)
    val effSfuFuncs = if (sfuFuncs.nonEmpty) sfuFuncs.toSeq else Seq(SfuFunc.Exp)
    val effRedOps = if (reduceOps.nonEmpty) reduceOps.toSeq else Seq(ReduceOpKind.Max)
    val needVpu = passes.exists {
      case _: VpuAluPassDesc | _: VpuSfuPassDesc | _: Pool2dPassDesc | _: RowNormPassDesc => true
      case _ => false
    }

    val wStorageBits = if (needW4 && !anyW8 && !isFloat) 4 else elemBits

    val addrCfg = AddrGen2DConfig(
      maxHIn = maxHIn max 2,
      maxWIn = maxWIn max 2,
      maxHOut = maxHOut max 2,
      maxWOut = maxWOut max 2,
      maxCChunks = maxCChunks max 2,
      maxKernelH = maxKH max 2,
      maxKernelW = maxKW max 2,
      maxStrideH = 4,
      maxStrideW = 4,
      maxPadTop = 2,
      maxPadLeft = 2,
      maxMemDepth = sramAWords
    )

    val pqCfg = PostQuantConfig(
      vecLanes = vecLanes,
      macK = macK,
      accBits = accBits,
      outElemBits = elemBits,
      multBits = 18,
      maxShiftBits = 6,
      enableBias = needBias || !engineCfg.pruneUnusedOps,
      enableRequant = needRequant || !engineCfg.pruneUnusedOps,
      enableRelu = needRelu || !engineCfg.pruneUnusedOps,
      enableZeroPointOut = false,
      outFmts = Seq(QuantFmt.I8),
      rounding = engineCfg.rounding
    )

    val vecCfg = VectorSfuCoreConfig(
      vecLanes = vecLanes,
      maxRowElems = maxRowElems,
      maxRows = maxRows max 2,
      maxLogWindow = 8,
      enabledAluOps = effAluOps,
      enabledSfuFuncs = effSfuFuncs,
      enabledReduceKinds = effRedOps,
      enableSoftmax = enSoftmax || !engineCfg.pruneUnusedOps,
      enableLayerNorm = enLayerNorm || !engineCfg.pruneUnusedOps,
      logBase = logBase,
      rounding = engineCfg.rounding,
      dspConfig = engineCfg.dspConfig
    )

    val profile = FoldedHwProfile(
      engineCfg = engineCfg,
      elemBits = elemBits,
      accBits = accBits,
      isFloat = isFloat,
      expBits = expBits,
      mantBits = mantBits,
      wStorageBits = wStorageBits,
      sramAWords = sramAWords,
      maxBiasEntries = maxBias,
      maxRowElems = maxRowElems,
      maxRows = maxRows,
      maxLogWindow = 8,
      addrCfg = addrCfg,
      postQuantCfg = pqCfg,
      vecCfg = vecCfg,
      needW4 = needW4,
      needVpu = needVpu,
      needPool2d = needPool2d,
      needCompact = needCompact,
      needSpillDma = spillUsed,
      needBiasScaleLoad = needBias || needRequant,
      needLnParamLoad = enLayerNorm
    )

    FoldedPlan(
      inputShape = inputShape,
      inputBaseWord = inAddr,
      inputWords = inWords,
      outputShape = nodeShapes.last,
      outputBaseWord = outBase,
      outputWords = outWords,
      hwProfile = profile,
      passes = passes.toSeq,
      totalBlobBytes = ddrCursor
    )
  }
}
