// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinalML.dtypes.FloatML
import spinalML.nn._

/** Complete elaborated execution schedule and memory map for [[GemmFoldedEngine]]. */
case class FoldedPlan(
  inputShape: Seq[Int],
  inputBaseWord: Int,
  inputWords: Int,
  outputShape: Seq[Int],
  outputBaseWord: Int,
  outputWords: Int,
  hwProfile: FoldedHwProfile,
  passes: Seq[FoldedPassDesc],
  totalBlobBytes: Int,
  totalSpillBytes: Int = 0,
  inputInDdr: Boolean = false,
  instrDdrOffsetBytes: Int = 0,
  instrBytes: Int = 0,
  instrStrideBytes: Int = 0,
  streamInstrFromDdr: Boolean = false,
  useBramBiasMul: Boolean = false
) {
  /** Pack all trained weights, biases, scale multipliers, LayerNorm params, and optional DDR3 instructions into `model.bin`. */
  def buildWeightBlob(paramsByLayer: Map[Int, FoldedLayerParams], axiDataWidth: Int): Array[Byte] = {
    val instrSection = if (streamInstrFromDdr && passes.nonEmpty) {
      val fields  = FoldedInstrCodec.layout(this)
      val encoded = passes.map(p => FoldedInstrCodec.encodePass(p, this, fields))
      Some((instrDdrOffsetBytes, instrStrideBytes, encoded))
    } else None
    FoldedWeightPacker.pack(hwProfile, passes, totalBlobBytes, paramsByLayer, axiDataWidth, instrSection)
  }
}

/**
 * Elaboration-time planner compiling declarative `Seq[LayerSpec]` + `EngineConfig`
 * into tiled, memory-allocated [[FoldedPlan]] instructions.
 */
object FoldedPlanner {

  /** Auto-stream instructions from DDR3 when a DDR region exists and pass count exceeds this threshold. */
  val DdrInstrThreshold: Int = 64

  private def alignUp(v: Int, align: Int): Int = ((v + align - 1) / align) * align

  private def shapeToSramWords(sh: Seq[Int], macK: Int): Int = sh.length match {
    case 3 => sh(0) * sh(1) * ((sh(2) + macK - 1) / macK)
    case 2 => sh(0) * ((sh(1) + macK - 1) / macK)
    case _ => (sh.product + macK - 1) / macK
  }

  /** First-fit / spill-aware allocator for active activation tensors in `SRAM_A`. */
  private class SramArena(totalWords: Int) {
    private case class Block(
      start: Int,
      words: Int,
      nodeIds: scala.collection.mutable.Set[Int],
      var lastUseLayer: Int
    )
    private val live = scala.collection.mutable.ArrayBuffer[Block]()

    /** Places each tensor against the longer-lived gap edge so free space stays next to the earliest-dying neighbor. */
    def findFree(words: Int): Option[Int] = {
      val sorted = live.sortBy(_.start)
      var cursor = 0
      var best: Option[(Int, Int, Int)] = None // (addr, holeNeighborLastUse, gapSize)

      def considerGap(gapStart: Int, gapEnd: Int, leftLastUse: Int, rightLastUse: Int): Unit = {
        val gapSize = gapEnd - gapStart
        if (gapSize >= words) {
          val (addr, holeNeighbor) =
            if (leftLastUse < rightLastUse) (gapEnd - words, leftLastUse)
            else (gapStart, rightLastUse)
          val take = best match {
            case None => true
            case Some((_, bestNeighbor, bestGap)) =>
              holeNeighbor < bestNeighbor || (holeNeighbor == bestNeighbor && gapSize < bestGap)
          }
          if (take) best = Some((addr, holeNeighbor, gapSize))
        }
      }

      var prevLastUse = Int.MaxValue
      for (b <- sorted) {
        considerGap(cursor, b.start, prevLastUse, b.lastUseLayer)
        if (b.start + b.words >= cursor) {
          cursor = b.start + b.words
          prevLastUse = b.lastUseLayer
        }
      }
      considerGap(cursor, totalWords, prevLastUse, Int.MaxValue)
      best.map(_._1)
    }

    def containsNode(nodeId: Int): Boolean = live.exists(_.nodeIds.contains(nodeId))

    def aliasNode(fromNodeId: Int, toNodeId: Int, toLastUse: Int): Unit = {
      live.find(_.nodeIds.contains(fromNodeId)).foreach { b =>
        b.nodeIds += toNodeId
        b.lastUseLayer = b.lastUseLayer max toLastUse
      }
    }

    def releaseDead(currentLayerIdx: Int): Unit = {
      live --= live.filter(_.lastUseLayer <= currentLayerIdx)
    }

    def evictAll(emitSpill: (Seq[Int], Int, Int) => Unit): Unit = {
      val snapshot = live.toSeq.sortBy(_.start)
      live.clear()
      for (b <- snapshot) emitSpill(b.nodeIds.toSeq, b.start, b.words)
    }

    def allocOrSpill(
      words: Int,
      nodeId: Int,
      lastUseLayer: Int,
      protectedNodes: Set[Int],
      emitSpill: (Seq[Int], Int, Int) => Unit // (victimNodeIds, sramBase, words)
    ): Int = {
      findFree(words) match {
        case Some(addr) =>
          live += Block(addr, words, scala.collection.mutable.Set(nodeId), lastUseLayer)
          addr
        case None =>
          var freed = false
          while (!freed) {
            val victim = live.filterNot(b => b.nodeIds.exists(protectedNodes.contains))
              .sortBy(-_.lastUseLayer)
              .headOption
              .getOrElse(
                throw new IllegalStateException(
                  s"SRAM_A budget ($totalWords words) too small to hold active tensor ($words words) alongside protected dependencies"))
            emitSpill(victim.nodeIds.toSeq, victim.start, victim.words)
            live -= victim
            freed = findFree(words).isDefined
          }
          val addr = findFree(words).get
          live += Block(addr, words, scala.collection.mutable.Set(nodeId), lastUseLayer)
          addr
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
    logBase: Double = Math.E,
    layerInputs: Seq[Seq[Int]] = Nil,
    hasDdr: Boolean = false
  ): FoldedPlan = {
    require(engineCfg.mode == EngineMode.GemmFolded, "FoldedPlanner requires EngineMode.GemmFolded")
    val effInputs = if (layerInputs.nonEmpty) layerInputs else DagGraph.fromSequential(inputShape, modelSpec).layerInputs

    val prevGlobal = GlobalData.get
    if (prevGlobal == null) GlobalData.reset(SpinalConfig())
    try {
      planImpl(dataType, inputShape, modelSpec, effInputs, paramsByLayer, engineCfg, axiDataWidth, accBits, logBase, hasDdr)
    } finally {
      if (prevGlobal == null) GlobalData.set(null)
    }
  }

  /** Convenience overload compiling a [[DagGraph]] directly. */
  def planGraph[T <: Data](
    dataType: HardType[T],
    graph: DagGraph,
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    axiDataWidth: Int,
    accBits: Int = 32,
    logBase: Double = Math.E
  ): FoldedPlan = plan(
    dataType = dataType,
    inputShape = graph.inputShape,
    modelSpec = graph.layers,
    paramsByLayer = paramsByLayer,
    engineCfg = engineCfg,
    axiDataWidth = axiDataWidth,
    accBits = accBits,
    logBase = logBase,
    layerInputs = graph.layerInputs
  )

  private def inferShapesAndLiveness(
    inputShape: Seq[Int],
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]]
  ): (Seq[Seq[Int]], Map[Int, Int], Map[Int, Int]) = {
    require(layerInputs.length == modelSpec.length,
      s"FoldedPlanner: layerInputs.length (${layerInputs.length}) must match modelSpec.length (${modelSpec.length})")
    val nodeShapes     = scala.collection.mutable.ArrayBuffer[Seq[Int]](inputShape)
    val nodeLastUse    = scala.collection.mutable.HashMap[Int, Int](0 -> 0).withDefaultValue(0)
    val consumerCounts = scala.collection.mutable.HashMap[Int, Int]().withDefaultValue(0)
    for ((spec, idx) <- modelSpec.zipWithIndex) {
      val nodeIdx = idx + 1
      val inNodes = layerInputs(idx)
      for (inp <- inNodes) {
        require(inp >= 0 && inp <= idx,
          s"FoldedPlanner: layer $idx (${spec.getClass.getSimpleName}) references invalid/forward node $inp")
        nodeLastUse(inp) = nodeLastUse(inp) max idx
        consumerCounts(inp) = consumerCounts(inp) + 1
      }
      val outShape = spec match {
        case _: Add =>
          require(inNodes.length == 2, s"Add requires 2 inputs (got ${inNodes.length})")
          val sa = nodeShapes(inNodes(0)); val sb = nodeShapes(inNodes(1))
          require(sa == sb, s"Add(${inNodes(0)}, ${inNodes(1)}) requires identical shapes: $sa vs $sb")
          sa
        case cc: Concat =>
          require(inNodes.length == 2, s"Concat requires 2 inputs (got ${inNodes.length})")
          val sa = nodeShapes(inNodes(0)); val sb = nodeShapes(inNodes(1))
          require(sa.length == sb.length, s"Concat rank mismatch: $sa vs $sb")
          val effAxis = if (cc.axis < 0) sa.length + cc.axis else cc.axis
          if (effAxis == 0) {
            require(sa.tail == sb.tail,
              s"Concat(${inNodes(0)}, ${inNodes(1)}, axis=0) requires identical tail shapes: $sa vs $sb")
            sa.updated(0, sa.head + sb.head)
          } else if (effAxis == sa.length - 1) {
            require(sa.dropRight(1) == sb.dropRight(1),
              s"Concat(${inNodes(0)}, ${inNodes(1)}, axis=$effAxis) requires identical leading shapes: $sa vs $sb")
            sa.dropRight(1) :+ (sa.last + sb.last)
          } else {
            throw new IllegalArgumentException(
              s"FoldedPlanner: Concat supports axis 0 or last/channel axis (${sa.length - 1} / -1), got axis=${cc.axis}")
          }
        case _ =>
          require(inNodes.length == 1, s"${spec.getClass.getSimpleName} requires 1 input (got ${inNodes.length})")
          spec.getOutShape(nodeShapes(inNodes.head))
      }
      nodeShapes += outShape
      nodeLastUse(nodeIdx) = nodeIdx
    }
    (nodeShapes.toSeq, nodeLastUse.toMap.withDefaultValue(0), consumerCounts.toMap.withDefaultValue(0))
  }

  private def gemmHasBias(spec: LayerSpec): Boolean = spec match {
    case c: Conv2D => c.hasBias
    case c: Conv1D => c.hasBias
    case l: Linear => l.hasBias
    case _         => false
  }

  private class FeatureAccumulator(
    inputShape: Seq[Int],
    engineCfg: EngineConfig,
    isFloat: Boolean,
    elemBits: Int,
    accBits: Int,
    expBits: Int,
    mantBits: Int,
    logBase: Double,
    sramAWords: Int
  ) {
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
    var maxHIn      = if (inputShape.length >= 3) inputShape(0) else 1
    var maxWIn      = if (inputShape.length >= 3) inputShape(1) else inputShape.headOption.getOrElse(1)
    var maxHOut     = maxHIn
    var maxWOut     = maxWIn
    var maxCChunks  = 4
    var maxKH       = 1
    var maxKW       = 1
    var maxPadTop   = 2
    var maxPadLeft  = 2
    var maxStrideH  = 4
    var maxStrideW  = 4
    var maxRowElems    = engineCfg.vecLanes
    var maxRows        = 1
    var maxLogWindow   = 8
    var needNonPow2Avg = false
    var maxAvgMulBits  = 1
    var maxAvgShift    = 8

    def avgParams(divisor: Int): (BigInt, Int) = {
      require(divisor >= 1, s"FoldedPlanner.avgParams expects divisor >= 1, got $divisor")
      maxLogWindow = maxLogWindow max log2Up(divisor)
      if (isPow2(divisor)) {
        (BigInt(0), log2Up(divisor))
      } else if (isFloat) {
        val (ae, am) = if (mantBits > 4) (8, 23) else (expBits, mantBits)
        val invBits = spinalML.ops.RequantizeMath.floatInvBits(divisor, ae, am)
        needNonPow2Avg = true
        maxAvgMulBits = maxAvgMulBits max (1 + ae + am)
        (invBits, 0)
      } else {
        val maxAbs = (BigInt(1) << elemBits) * BigInt(divisor)
        val p = spinalML.ops.RequantizeMath.reciprocalParams(divisor, maxAbs, engineCfg.rounding)
        needNonPow2Avg = true
        maxAvgMulBits = maxAvgMulBits max p.mulBits
        maxAvgShift = maxAvgShift max p.shift
        (p.mul, p.shift)
      }
    }

    private val macK = engineCfg.macK
    private val vecLanes = engineCfg.vecLanes

    def recordShapes(shIn: Seq[Int], shOut: Seq[Int]): Unit = {
      if (shIn.length >= 3) { maxHIn = maxHIn max shIn(0); maxWIn = maxWIn max shIn(1) }
      else if (shIn.length == 2) { maxWIn = maxWIn max shIn(0) }
      if (shOut.length >= 3) { maxHOut = maxHOut max shOut(0); maxWOut = maxWOut max shOut(1) }
      else if (shOut.length == 2) { maxWOut = maxWOut max shOut(0) }
    }

    private def recordGemmParams(inC: Int, outC: Int, wIs4Bit: Boolean, hasBiasSpec: Boolean): Unit = {
      maxCChunks = maxCChunks max ((inC + macK - 1) / macK) max ((outC + macK - 1) / macK)
      if (wIs4Bit) needW4 = true else anyW8 = true
      if (hasBiasSpec) needBias = true
      if (!isFloat) needRequant = true
    }

    def scanGemm(spec: LayerSpec, p: FoldedLayerParams): Unit = spec match {
      case c: Conv2D =>
        maxKH = maxKH max c.kernelSize; maxKW = maxKW max c.kernelSize
        maxPadTop = maxPadTop max c.padTop; maxPadLeft = maxPadLeft max c.padLeft
        maxStrideH = maxStrideH max c.stride; maxStrideW = maxStrideW max c.stride
        val w4 = c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
        recordGemmParams(c.inChannels, c.outChannels, w4, c.hasBias)
        maxBias = maxBias max (c.outChannels min engineCfg.maxTileN)
      case c: Conv1D =>
        maxKW = maxKW max c.kernelSize
        maxStrideW = maxStrideW max c.stride
        val w4 = c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
        recordGemmParams(c.inChannels, c.outChannels, w4, c.hasBias)
      case l: Linear =>
        val w4 = l.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
        recordGemmParams(l.inFeatures, l.outFeatures, w4, l.hasBias)
      case _ =>
    }

    def scanConcat(spec: LayerSpec, shA: Seq[Int], shB: Seq[Int]): Unit = spec match {
      case cc: Concat =>
        val effAxis = if (cc.axis < 0) shA.length + cc.axis else cc.axis
        if (effAxis != 0 && effAxis == shA.length - 1) {
          val chA = shA.last
          val chB = shB.last
          maxCChunks  = maxCChunks max ((chA + macK - 1) / macK) max ((chB + macK - 1) / macK)
          maxRowElems = maxRowElems max alignUp(chB, vecLanes)
        }
      case _ =>
    }

    def scanVectorOrPool(spec: LayerSpec, shIn: Seq[Int], shOut: Seq[Int]): Unit = spec match {
      case _: ReLU        => needRelu = true; aluOps += VecAluOp.Relu; recordFlatRows(shOut)
      case _: LeakyReLU   => aluOps += VecAluOp.LeakyRelu; recordFlatRows(shOut)
      case _: Add         => aluOps += VecAluOp.Add; recordFlatRows(shOut)
      case _: Requantize  => needRequant = true
      case p: MaxPool2D   => recordPool(p.poolSize, p.poolSize, ReduceOpKind.Max)
      case p: AvgPool2D   => recordPool(p.poolSize, p.poolSize, ReduceOpKind.Sum); avgParams(p.poolSize * p.poolSize)
      case p: MaxPool1D   => recordPool(1, p.poolSize, ReduceOpKind.Max)
      case p: AvgPool1D   => recordPool(1, p.poolSize, ReduceOpKind.Sum); avgParams(p.poolSize)
      case _: Sigmoid     => sfuFuncs += SfuFunc.Sigmoid; recordFlatRows(shOut)
      case _: Tanh        => sfuFuncs += SfuFunc.Tanh; recordFlatRows(shOut)
      case _: Softmax     => recordSoftmax(shIn)
      case l: LayerNorm1D => recordLayerNorm(shIn, l.features); avgParams(l.features)
      case _              =>
    }

    private def recordFlatRows(shOut: Seq[Int]): Unit = {
      maxRowElems = maxRowElems max macK
      maxRows     = maxRows max shapeToSramWords(shOut, macK)
    }

    private def recordPool(kH: Int, kW: Int, kind: ReduceOpKind): Unit = {
      needPool2d = true; reduceOps += kind
      maxKH = maxKH max kH; maxKW = maxKW max kW
      maxRowElems = maxRowElems max alignUp(kH * kW * vecLanes, vecLanes)
    }

    private def recordSoftmax(shIn: Seq[Int]): Unit = {
      enSoftmax = true
      aluOps ++= Seq(VecAluOp.Sub, VecAluOp.Mul)
      sfuFuncs ++= Seq(SfuFunc.Exp, SfuFunc.Reciprocal)
      reduceOps ++= Seq(ReduceOpKind.Max, ReduceOpKind.Sum)
      maxRowElems = maxRowElems max alignUp(shIn.last, vecLanes)
      maxRows     = maxRows max (shIn.dropRight(1).product max 1)
    }

    private def recordLayerNorm(shIn: Seq[Int], features: Int): Unit = {
      enLayerNorm = true
      aluOps ++= Seq(VecAluOp.Add, VecAluOp.Sub, VecAluOp.Mul, VecAluOp.ScaleAdd)
      sfuFuncs += SfuFunc.Rsqrt; reduceOps += ReduceOpKind.Sum
      maxRowElems = maxRowElems max alignUp(features, vecLanes)
      maxRows     = maxRows max (shIn.dropRight(1).product max 1)
    }

    private case class VpuPassBounds(
      aluOps: Set[VecAluOp],
      sfuFuncs: Set[SfuFunc],
      redOps: Set[ReduceOpKind],
      maxRows: Int,
      nonPow2Avg: Boolean,
      avgMulBits: Int,
      avgShift: Int
    )

    private def collectVpuPassBounds(passes: Seq[FoldedPassDesc]): VpuPassBounds = {
      val aSet = scala.collection.mutable.LinkedHashSet[VecAluOp]()
      val sSet = scala.collection.mutable.LinkedHashSet[SfuFunc]()
      val rSet = scala.collection.mutable.LinkedHashSet[ReduceOpKind]()
      var rows = 1
      var nonPow2 = false
      var mulBits = 1
      var shift   = 8
      def recordAvg(avgMul: BigInt, avgShift: Int): Unit = {
        if (avgMul != BigInt(0)) {
          nonPow2 = true
          mulBits = mulBits max (avgMul.bitLength max 1)
        }
        shift = shift max avgShift
      }
      passes.foreach {
        case a: VpuAluPassDesc  => aSet += a.op; rows = rows max a.totalWords
        case s: VpuSfuPassDesc  => sSet += s.func; rows = rows max s.totalWords
        case p: Pool2dPassDesc  =>
          rSet += (if (p.isAvg) ReduceOpKind.Sum else ReduceOpKind.Max)
          if (p.isAvg) recordAvg(p.avgMul, p.avgShift)
        case r: RowNormPassDesc =>
          rows = rows max r.numRows
          if (r.isLayerNorm) recordAvg(r.avgMul, r.log2Elems)
        case _ =>
      }
      VpuPassBounds(aSet.toSet, sSet.toSet, rSet.toSet, rows, nonPow2, mulBits, shift)
    }

    private def resolveOps[T](prune: Boolean, scanned: Seq[T], used: Set[T], hasRowNorm: Boolean, fallback: Seq[T]): Seq[T] =
      if (!prune) (if (scanned.nonEmpty) scanned else fallback)
      else if (used.nonEmpty) used.toSeq
      else if (hasRowNorm) Seq.empty
      else fallback

    def buildProfile(expBits: Int, mantBits: Int, passes: Seq[FoldedPassDesc], spillUsed: Boolean): FoldedHwProfile = {
      val needVpu = passes.exists {
        case _: VpuAluPassDesc | _: VpuSfuPassDesc | _: Pool2dPassDesc | _: RowNormPassDesc => true
        case _ => false
      }
      val wStorageBits = if (needW4 && !anyW8 && !isFloat) 4 else elemBits

      val addrCfg = AddrGen2DConfig(
        maxHIn = maxHIn max 2, maxWIn = maxWIn max 2,
        maxHOut = maxHOut max 2, maxWOut = maxWOut max 2,
        maxCChunks = maxCChunks max 2, maxKernelH = maxKH max 2, maxKernelW = maxKW max 2,
        maxStrideH = maxStrideH, maxStrideW = maxStrideW, maxPadTop = maxPadTop, maxPadLeft = maxPadLeft, maxMemDepth = sramAWords
      )
      val pqCfg = PostQuantConfig(
        vecLanes = vecLanes, macK = macK, accBits = accBits, outElemBits = elemBits,
        multBits = 18, maxShiftBits = 6,
        enableBias = needBias || !engineCfg.pruneUnusedOps,
        enableRequant = needRequant || !engineCfg.pruneUnusedOps,
        enableRelu = needRelu || !engineCfg.pruneUnusedOps,
        enableZeroPointOut = false, outFmts = Seq(QuantFmt.I8), rounding = engineCfg.rounding
      )
      // Size VectorSfuCore strictly from passes actually executed by VectorSfuCore
      // (ignores fused Conv+ReLU and streamed GlobalAvgPassDesc when pruneUnusedOps=true).
      val vb = collectVpuPassBounds(passes)
      val hasRn       = enLayerNorm || enSoftmax
      val effAluOps   = resolveOps(engineCfg.pruneUnusedOps, aluOps.toSeq, vb.aluOps, hasRn, Seq(VecAluOp.Add))
      val effSfuFuncs = resolveOps(engineCfg.pruneUnusedOps, sfuFuncs.toSeq, vb.sfuFuncs, hasRn, Seq(SfuFunc.Exp))
      val effRedOps   = resolveOps(engineCfg.pruneUnusedOps, reduceOps.toSeq, vb.redOps, hasRn, Seq(ReduceOpKind.Max))
      val effMaxRows  = if (engineCfg.pruneUnusedOps) vb.maxRows else maxRows

      val vecCfg = VectorSfuCoreConfig(
        vecLanes = vecLanes, maxRowElems = maxRowElems, maxRows = effMaxRows max 2, maxLogWindow = maxLogWindow,
        enabledAluOps = effAluOps, enabledSfuFuncs = effSfuFuncs, enabledReduceKinds = effRedOps,
        enableSoftmax = enSoftmax || !engineCfg.pruneUnusedOps,
        enableLayerNorm = enLayerNorm || !engineCfg.pruneUnusedOps,
        enableNonPow2Avg = vb.nonPow2Avg, avgMulBits = vb.avgMulBits, maxAvgShift = vb.avgShift,
        logBase = logBase, rounding = engineCfg.rounding, dspConfig = engineCfg.dspConfig
      )
      FoldedHwProfile(
        engineCfg = engineCfg, elemBits = elemBits, accBits = accBits,
        isFloat = isFloat, expBits = expBits, mantBits = mantBits, wStorageBits = wStorageBits,
        sramAWords = sramAWords, maxBiasEntries = maxBias, maxRowElems = maxRowElems, maxRows = effMaxRows,
        maxLogWindow = maxLogWindow, addrCfg = addrCfg, postQuantCfg = pqCfg, vecCfg = vecCfg,
        needW4 = needW4, needVpu = needVpu, needPool2d = needPool2d, needCompact = needCompact,
        needSpillDma = spillUsed, needBiasScaleLoad = needBias || needRequant, needLnParamLoad = enLayerNorm
      )
    }
  }

  private object BandTiling {
    case class Spec(
      tileH: Int,
      maxBandInRows: Int,
      inRowWords: Int,
      outRowWords: Int,
      inRowBytes: Int,
      outRowBytes: Int
    ) {
      def maxBandInWords: Int = maxBandInRows * inRowWords
      def maxBandOutWords: Int = tileH * outRowWords
    }

    def bandInBounds(
      yOutStart: Int, bandHOut: Int, hIn: Int, kH: Int, strideH: Int, padTop: Int
    ): (Int, Int, Int) = {
      val rawYInStart = yOutStart * strideH - padTop
      val effPadTop   = (-rawYInStart) max 0
      val yInStart    = rawYInStart max 0
      val yInEnd      = hIn min ((yOutStart + bandHOut - 1) * strideH + kH - padTop)
      (yInStart, (yInEnd - yInStart) max 1, effPadTop)
    }

    def maxBandInRows(hIn: Int, hOut: Int, kH: Int, strideH: Int, padTop: Int, tileH: Int): Int = {
      var best = 1
      var yOut = 0
      while (yOut < hOut) {
        val bh = (hOut - yOut) min tileH
        best = best max bandInBounds(yOut, bh, hIn, kH, strideH, padTop)._2
        yOut += bh
      }
      best
    }

    def rowAligned(wIn: Int, inC: Int, wOut: Int, outC: Int, macK: Int, wordBytes: Int, axiBytes: Int, inRowBytesOverride: Option[Int] = None): Boolean = {
      val inRowBytes  = inRowBytesOverride.getOrElse(wIn * ((inC + macK - 1) / macK) * wordBytes)
      val outRowBytes = wOut * ((outC + macK - 1) / macK) * wordBytes
      if (wordBytes % 4 == 0) (inRowBytes % 4 == 0) && (outRowBytes % 4 == 0)
      else (inRowBytes % axiBytes == 0) && (outRowBytes % axiBytes == 0)
    }

    def choose(
      hIn: Int, wIn: Int, inC: Int, hOut: Int, wOut: Int, outC: Int,
      kH: Int, strideH: Int, padTop: Int, sramAWords: Int, macK: Int, wordBytes: Int, axiBytes: Int,
      inRowBytesOverride: Option[Int] = None
    ): Option[Spec] = {
      if (!rowAligned(wIn, inC, wOut, outC, macK, wordBytes, axiBytes, inRowBytesOverride)) return None
      val inRowWords  = wIn * ((inC + macK - 1) / macK)
      val outRowWords = wOut * ((outC + macK - 1) / macK)
      val inRowBytes  = inRowBytesOverride.getOrElse(inRowWords * wordBytes)
      var tileH = hOut
      while (tileH >= 1) {
        val maxInRows = maxBandInRows(hIn, hOut, kH, strideH, padTop, tileH)
        if (maxInRows * inRowWords + tileH * outRowWords <= sramAWords) {
          return Some(Spec(tileH, maxInRows, inRowWords, outRowWords, inRowBytes, outRowWords * wordBytes))
        }
        tileH -= 1
      }
      None
    }

    def concatRowAligned(cChunksA: Int, cChunksB: Int, cChunksOut: Int, wordBytes: Int, axiBytes: Int): Boolean = {
      val aB = cChunksA * wordBytes
      val bB = cChunksB * wordBytes
      val oB = cChunksOut * wordBytes
      if (wordBytes % 4 == 0) (aB % 4 == 0) && (bB % 4 == 0) && (oB % 4 == 0)
      else (aB % axiBytes == 0) && (bB % axiBytes == 0) && (oB % axiBytes == 0)
    }

    def minBandWords(
      hIn: Int, wIn: Int, inC: Int, hOut: Int, wOut: Int, outC: Int,
      kH: Int, strideH: Int, padTop: Int, macK: Int, wordBytes: Int, axiBytes: Int,
      inRowBytesOverride: Option[Int] = None
    ): Option[Int] = {
      if (!rowAligned(wIn, inC, wOut, outC, macK, wordBytes, axiBytes, inRowBytesOverride)) return None
      val inRowWords  = wIn * ((inC + macK - 1) / macK)
      val outRowWords = wOut * ((outC + macK - 1) / macK)
      val maxInRows   = maxBandInRows(hIn, hOut, kH, strideH, padTop, tileH = 1)
      Some(maxInRows * inRowWords + outRowWords)
    }
  }

  private class PassScheduler(
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]],
    nodeShapes: Seq[Seq[Int]],
    nodeLastUse: Map[Int, Int],
    consumerCounts: Map[Int, Int],
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    isFloat: Boolean,
    elemBits: Int,
    axiBytes: Int,
    wordBytes: Int,
    features: FeatureAccumulator,
    sramAWords: Int,
    inputInDdr: Boolean = false,
    inDense: Boolean = false
  ) {
    val passes        = scala.collection.mutable.ArrayBuffer[FoldedPassDesc]()
    val nodeWordAddrs = scala.collection.mutable.HashMap[Int, Int]()
    val spilledSlots  = scala.collection.mutable.HashMap[Int, (Int, Int)]() // nodeId -> (ddrByteOff, words)
    val arena         = new SramArena(sramAWords)
    var ddrCursor     = 0
    var spillCursor   = 0
    var spillUsed     = false
    var wBankCursor   = 0

    private val macN = engineCfg.macN
    private val macK = engineCfg.macK
    private val vecLanes = engineCfg.vecLanes

    private def onEvict(victimNodeIds: Seq[Int], sramBase: Int, words: Int): Unit = {
      spillUsed = true
      val existingOff = victimNodeIds.flatMap(nid => spilledSlots.get(nid).map(_._1)).headOption
      val off = existingOff.getOrElse {
        val o = spillCursor
        spillCursor += alignUp(words * wordBytes, axiBytes)
        o
      }
      victimNodeIds.foreach(nid => spilledSlots(nid) = (off, words))
      passes += DmaSpillPassDesc(isStore = true, sramBase, off, words)
    }

    private def allocDst(words: Int, outNodeId: Int, protectedNodes: Set[Int]): Int = {
      arena.allocOrSpill(words, outNodeId, nodeLastUse(outNodeId), protectedNodes, onEvict)
    }

    private def ensureLoaded(nodeId: Int, protectedNodes: Set[Int]): Int = {
      if (arena.containsNode(nodeId)) return nodeWordAddrs(nodeId)
      val (spillOff, words) = spilledSlots.getOrElse(nodeId,
        throw new IllegalStateException(s"Spilled node $nodeId reload lookup missing"))
      val reloadAddr = arena.allocOrSpill(words, nodeId, nodeLastUse(nodeId), protectedNodes, onEvict)
      passes += DmaSpillPassDesc(isStore = false, reloadAddr, spillOff, words)
      nodeWordAddrs(nodeId) = reloadAddr
      reloadAddr
    }

    def scheduleAll(inputWords: Int): Unit = {
      if (!inputInDdr) {
        nodeWordAddrs(0) = arena.allocOrSpill(inputWords, nodeId = 0, nodeLastUse(0), Set.empty, (_, _, _) => ())
      } else {
        nodeWordAddrs(0) = 0
      }
      var idx = 0
      while (idx < modelSpec.length) {
        idx = scheduleOne(idx)
      }
      ensureLoaded(modelSpec.length, Set.empty)
    }

    private def prepareTiledBuffers(inNode: Int, outNodeId: Int, aliasOutNodeId: Option[Int], outWords: Int): (Int, Boolean, Int) = {
      arena.evictAll(onEvict)
      val inUsePrimary = (inNode == 0) && inputInDdr
      val inDdrBase = if (inUsePrimary) 0 else spilledSlots.getOrElse(inNode,
        throw new IllegalStateException(s"Tiled input node $inNode missing from DDR slots"))._1
      val outDdrOff = spillCursor
      spillCursor += alignUp(outWords * wordBytes, axiBytes)
      spillUsed = true
      spilledSlots(outNodeId) = (outDdrOff, outWords)
      nodeWordAddrs(outNodeId) = 0
      aliasOutNodeId.foreach { aid =>
        spilledSlots(aid) = (outDdrOff, outWords)
        nodeWordAddrs(aid) = 0
      }
      (inDdrBase, inUsePrimary, outDdrOff)
    }

    private def allocGemmWeights(nTot: Int, kTiles: Int, totalChunks: Int, wWordBytes: Int): Int = {
      val layerDdrOff = ddrCursor
      for (nStart <- 0 until nTot by engineCfg.maxTileN; kt <- 0 until kTiles) {
        val curN       = (nTot - nStart) min engineCfg.maxTileN
        val kOff       = kt * engineCfg.maxChunksK
        val curChunks  = (totalChunks - kOff) min engineCfg.maxChunksK
        val wWordsTile = ((curN + macN - 1) / macN) * curChunks
        val wTotalB    = alignUp(wWordsTile * wWordBytes, axiBytes) + alignUp(curN * 8, axiBytes)
        ddrCursor += wTotalB
        wBankCursor += 1
      }
      layerDdrOff
    }

    private def scheduleOne(idx: Int): Int = {
      val spec      = modelSpec(idx)
      val outNodeId = idx + 1
      val inNodes   = layerInputs(idx)
      val inNode    = inNodes.head
      val inShape   = nodeShapes(inNode)
      val outShape  = nodeShapes(outNodeId)

      spec match {
        case _: Flatten =>
          emitFlatten(idx, inNode, outNodeId, inShape, outShape); idx + 1
        case _: Conv2D | _: Conv1D | _: Linear =>
          emitGemm(idx, inNode, outNodeId, spec, inShape)
        case mp: MaxPool2D =>
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = false, avgShift = 0, avgMul = BigInt(0), hIn = inShape(0), wIn = inShape(1), hOut = outShape(0), wOut = outShape(1), kH = mp.poolSize, kW = mp.poolSize, stride = mp.stride); idx + 1
        case ap: AvgPool2D =>
          val (mul, sh) = features.avgParams(ap.poolSize * ap.poolSize)
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = true, avgShift = sh, avgMul = mul, hIn = inShape(0), wIn = inShape(1), hOut = outShape(0), wOut = outShape(1), kH = ap.poolSize, kW = ap.poolSize, stride = ap.stride); idx + 1
        case mp: MaxPool1D =>
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = false, avgShift = 0, avgMul = BigInt(0), hIn = 1, wIn = inShape(0), hOut = 1, wOut = outShape(0), kH = 1, kW = mp.poolSize, stride = mp.stride); idx + 1
        case ap: AvgPool1D =>
          val (mul, sh) = features.avgParams(ap.poolSize)
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = true, avgShift = sh, avgMul = mul, hIn = 1, wIn = inShape(0), hOut = 1, wOut = outShape(0), kH = 1, kW = ap.poolSize, stride = ap.stride); idx + 1
        case _: Add =>
          val a = inNodes(0)
          val b = inNodes(1)
          ensureLoaded(a, Set(b))
          ensureLoaded(b, Set(a))
          val dstB = allocDst(shapeToSramWords(outShape, macK), outNodeId, Set(a, b))
          passes += VpuAluPassDesc(VecAluOp.Add, nodeWordAddrs(a), nodeWordAddrs(b), dstB, shapeToSramWords(outShape, macK), outShape.product, 0)
          nodeWordAddrs(outNodeId) = dstB; arena.releaseDead(idx); idx + 1
        case cc: Concat =>
          emitConcat(idx, inNodes(0), inNodes(1), outNodeId, cc, outShape); idx + 1
        case lr: LeakyReLU =>
          ensureLoaded(inNode, Set.empty)
          emitUnaryAlu(idx, inNode, outNodeId, outShape, VecAluOp.LeakyRelu, lr.shift); idx + 1
        case _: ReLU =>
          ensureLoaded(inNode, Set.empty)
          emitUnaryAlu(idx, inNode, outNodeId, outShape, VecAluOp.Relu, 0); idx + 1
        case _: Sigmoid | _: Tanh =>
          ensureLoaded(inNode, Set.empty)
          val fn = if (spec.isInstanceOf[Sigmoid]) SfuFunc.Sigmoid else SfuFunc.Tanh
          val words = shapeToSramWords(outShape, macK)
          val dstB = allocDst(words, outNodeId, Set(inNode))
          passes += VpuSfuPassDesc(fn, nodeWordAddrs(inNode), dstB, words, outShape.product)
          nodeWordAddrs(outNodeId) = dstB; arena.releaseDead(idx); idx + 1
        case _: Softmax =>
          ensureLoaded(inNode, Set.empty)
          emitRowNorm(idx, inNode, outNodeId, inShape, outShape, isLayerNorm = false, inShape.last); idx + 1
        case ln: LayerNorm1D =>
          ensureLoaded(inNode, Set.empty)
          emitRowNorm(idx, inNode, outNodeId, inShape, outShape, isLayerNorm = true, ln.features); idx + 1
        case other =>
          throw new IllegalArgumentException(s"FoldedPlanner: unsupported LayerSpec ${other.getClass.getSimpleName}")
      }
    }

    private def emitConcat(idx: Int, a: Int, b: Int, outNodeId: Int, cc: Concat, outShape: Seq[Int]): Unit = {
      val shA = nodeShapes(a)
      val shB = nodeShapes(b)
      val effAxis = if (cc.axis < 0) shA.length + cc.axis else cc.axis
      val inAWords = shapeToSramWords(shA, macK)
      val inBWords = shapeToSramWords(shB, macK)
      val outWords = shapeToSramWords(outShape, macK)
      if (effAxis == 0) {
        ensureLoaded(a, Set(b))
        ensureLoaded(b, Set(a))
        val dstB = allocDst(outWords, outNodeId, Set(a, b))
        passes += ConcatPassDesc(false, nodeWordAddrs(a), nodeWordAddrs(b), dstB, inAWords, inBWords, 1, 1, 1)
        nodeWordAddrs(outNodeId) = dstB
        arena.releaseDead(idx)
        return
      }

      val numRows    = if (shA.length >= 2) shA.dropRight(1).product else 1
      val chA        = shA.last
      val chB        = shB.last
      val chOut      = outShape.last
      val cChunksA   = (chA + macK - 1) / macK
      val cChunksB   = (chB + macK - 1) / macK
      val cChunksOut = (chOut + macK - 1) / macK
      val canTile    = engineCfg.spatialTiling && !(inDense && inputInDdr && (a == 0 || b == 0)) &&
        (inAWords + inBWords + outWords > sramAWords) &&
        BandTiling.concatRowAligned(cChunksA, cChunksB, cChunksOut, wordBytes, axiBytes)

      if (!canTile) {
        ensureLoaded(a, Set(b))
        ensureLoaded(b, Set(a))
        val dstB = allocDst(outWords, outNodeId, Set(a, b))
        passes += ConcatPassDesc(true, nodeWordAddrs(a), nodeWordAddrs(b), dstB, numRows, cChunksB, cChunksA, chA, chB)
        nodeWordAddrs(outNodeId) = dstB
        arena.releaseDead(idx)
        return
      }

      arena.evictAll(onEvict)
      val aUsePrimary = (a == 0) && inputInDdr
      val bUsePrimary = (b == 0) && inputInDdr
      val ddrA = if (aUsePrimary) 0 else spilledSlots.getOrElse(a,
        throw new IllegalStateException(s"Tiled Concat input node $a missing from DDR slots"))._1
      val ddrB = if (bUsePrimary) 0 else spilledSlots.getOrElse(b,
        throw new IllegalStateException(s"Tiled Concat input node $b missing from DDR slots"))._1
      val outDdrOff = spillCursor
      spillCursor += alignUp(outWords * wordBytes, axiBytes)
      spillUsed = true
      spilledSlots(outNodeId) = (outDdrOff, outWords)
      nodeWordAddrs(outNodeId) = 0

      val rowWordsTot = cChunksA + cChunksB + cChunksOut
      val rowsPerBand = (sramAWords / rowWordsTot) min numRows
      require(rowsPerBand >= 1, s"FoldedPlanner: sramAWords=$sramAWords too small for 1 Concat row ($rowWordsTot words)")
      val rowBytesA   = cChunksA * wordBytes
      val rowBytesB   = cChunksB * wordBytes
      val rowBytesOut = cChunksOut * wordBytes
      var r = 0
      while (r < numRows) {
        val br    = (numRows - r) min rowsPerBand
        val wA    = br * cChunksA
        val wB    = br * cChunksB
        val wOut  = br * cChunksOut
        val aBase = 0
        val bBase = wA
        val oBase = wA + wB
        passes += DmaSpillPassDesc(false, aBase, ddrA + r * rowBytesA, wA, aUsePrimary)
        passes += DmaSpillPassDesc(false, bBase, ddrB + r * rowBytesB, wB, bUsePrimary)
        passes += ConcatPassDesc(true, aBase, bBase, oBase, br, cChunksB, cChunksA, chA, chB)
        passes += DmaSpillPassDesc(true, oBase, outDdrOff + r * rowBytesOut, wOut, false)
        r += br
      }
    }

    private def emitFlatten(idx: Int, inNode: Int, outNodeId: Int, inShape: Seq[Int], outShape: Seq[Int]): Unit = {
      val inBase = ensureLoaded(inNode, Set.empty)
      if (inShape.length == 3 && (inShape(0) * inShape(1) > 1) && (inShape(2) % macK != 0)) {
        features.needCompact = true
        val dstAddr = allocDst(shapeToSramWords(outShape, macK), outNodeId, Set(inNode))
        passes += CompactFlattenPassDesc(inBase, dstAddr, numPixels = inShape(0) * inShape(1),
          channels = inShape(2), cChunks = (inShape(2) + macK - 1) / macK)
        nodeWordAddrs(outNodeId) = dstAddr
      } else {
        arena.aliasNode(inNode, outNodeId, nodeLastUse(outNodeId))
        nodeWordAddrs(outNodeId) = inBase
      }
      arena.releaseDead(idx)
    }

    private def emitUnaryAlu(idx: Int, inNode: Int, outNodeId: Int, outShape: Seq[Int], op: VecAluOp, shift: Int): Unit = {
      val inB   = nodeWordAddrs(inNode)
      val words = shapeToSramWords(outShape, macK)
      val dstB  = allocDst(words, outNodeId, Set(inNode))
      passes += VpuAluPassDesc(op, inB, inB, dstB, words, outShape.product, shift)
      nodeWordAddrs(outNodeId) = dstB
      arena.releaseDead(idx)
    }

    private def emitPool(
      idx: Int, inNode: Int, outNodeId: Int, inShape: Seq[Int], outShape: Seq[Int],
      isAvg: Boolean, avgShift: Int, avgMul: BigInt, hIn: Int, wIn: Int, hOut: Int, wOut: Int, kH: Int, kW: Int, stride: Int
    ): Unit = {
      val ch       = outShape.last
      val cc       = (ch + macK - 1) / macK
      val inWords  = shapeToSramWords(inShape, macK)
      val outWords = shapeToSramWords(outShape, macK)
      val is2d     = inShape.length == 3 && outShape.length == 3
      val canStreamGap = engineCfg.spatialTiling && is2d && !isFloat && elemBits == 8 && wordBytes == 4 &&
        isAvg && hOut == 1 && wOut == 1 && kH == hIn && kW == wIn &&
        (inWords + outWords > sramAWords) && !(inNode == 0 && inputInDdr && inDense)
      if (canStreamGap) {
        val accWords  = cc * macK
        val freeForIn = sramAWords - accWords - outWords
        val totalPx   = hIn * wIn
        val chunkPx   = (freeForIn / cc) min totalPx
        if (chunkPx >= 1) {
          val (inDdrBase, inUsePrimary, outDdrOff) = prepareTiledBuffers(inNode, outNodeId, None, outWords)
          val pxBytes   = cc * wordBytes
          val accBase   = chunkPx * cc
          val dstBase   = accBase + accWords
          var pStart    = 0
          while (pStart < totalPx) {
            val bp      = (totalPx - pStart) min chunkPx
            val isFirst = pStart == 0
            val isLast  = (pStart + bp) == totalPx
            passes += DmaSpillPassDesc(false, 0, inDdrBase + pStart * pxBytes, bp * cc, inUsePrimary)
            passes += GlobalAvgPassDesc(0, accBase, dstBase, bp, cc, isFirst, isLast, avgShift, avgMul)
            if (isLast) {
              passes += DmaSpillPassDesc(true, dstBase, outDdrOff, outWords, false)
            }
            pStart += bp
          }
          return
        }
      }
      val inRowBytesOv = if (inNode == 0 && inputInDdr && inDense) Some(wIn * inShape.last * (elemBits / 8)) else None
      val bandOpt  = if (engineCfg.spatialTiling && is2d && (inWords + outWords > sramAWords || (inNode == 0 && inputInDdr))) {
        BandTiling.choose(hIn, wIn, inShape.last, hOut, wOut, ch, kH, stride, 0, sramAWords, macK, wordBytes, axiBytes, inRowBytesOv)
      } else None
      bandOpt match {
        case Some(bt) =>
          val (inDdrBase, inUsePrimary, outDdrOff) = prepareTiledBuffers(inNode, outNodeId, None, outWords)
          val dstBase = bt.maxBandInWords
          var yOut = 0
          while (yOut < hOut) {
            val bh = (hOut - yOut) min bt.tileH
            val (yInStart, bandHIn, _) = BandTiling.bandInBounds(yOut, bh, hIn, kH, stride, 0)
            passes += DmaSpillPassDesc(false, 0, inDdrBase + yInStart * bt.inRowBytes, bandHIn * bt.inRowWords, inUsePrimary)
            passes += Pool2dPassDesc(isAvg, avgShift, 0, bandHIn, wIn, cc, dstBase, bh, wOut, kH, kW, stride, avgMul)
            passes += DmaSpillPassDesc(true, dstBase, outDdrOff + yOut * bt.outRowBytes, bh * bt.outRowWords, false)
            yOut += bh
          }
        case None =>
          val inB  = ensureLoaded(inNode, Set.empty)
          val dstB = allocDst(outWords, outNodeId, Set(inNode))
          passes += Pool2dPassDesc(isAvg, avgShift, inB, hIn, wIn, cc, dstB, hOut, wOut, kH, kW, stride, avgMul)
          nodeWordAddrs(outNodeId) = dstB
          arena.releaseDead(idx)
      }
    }

    private def emitRowNorm(idx: Int, inNode: Int, outNodeId: Int, inShape: Seq[Int], outShape: Seq[Int], isLayerNorm: Boolean, cols: Int): Unit = {
      val rows  = if (inShape.length >= 2) inShape.dropRight(1).product else 1
      val words = shapeToSramWords(outShape, macK)
      val dstB  = allocDst(words, outNodeId, Set(inNode))
      val (paramOff, paramBeats) = if (isLayerNorm) {
        val beats = (cols + vecLanes - 1) / vecLanes
        val beatB = alignUp(2 * vecLanes * (elemBits / 8), axiBytes)
        val off   = ddrCursor
        ddrCursor += beats * beatB
        (off, beats)
      } else (0, 0)
      val (avgMul, avgShift) = if (isLayerNorm) features.avgParams(cols) else (BigInt(0), log2Up(cols))
      passes += RowNormPassDesc(isLayerNorm, nodeWordAddrs(inNode), dstB, rows, cols, avgShift, paramOff, paramBeats, idx, avgMul)
      nodeWordAddrs(outNodeId) = dstB
      arena.releaseDead(idx)
    }

    private def gemmDims(spec: LayerSpec, inShape: Seq[Int]): (Boolean, Int, Int, Int, Int, Int, Int, Int, Int, Int, Boolean) = spec match {
      case c: Conv2D =>
        val sh = c.getOutShape(inShape)
        (false, sh(0) * sh(1), c.outChannels, inShape(0), inShape(1), sh(0), sh(1), c.inChannels, c.kernelSize, c.kernelSize,
          c.customWeightType.exists(_.getBitsWidth == 4))
      case c: Conv1D =>
        val sh = c.getOutShape(inShape)
        (false, sh(0), c.outChannels, 1, inShape(0), 1, sh(0), c.inChannels, 1, c.kernelSize,
          c.customWeightType.exists(_.getBitsWidth == 4))
      case l: Linear =>
        val rows = if (inShape.length >= 2) inShape.dropRight(1).product else 1
        (true, rows, l.outFeatures, 1, 1, 1, 1, l.inFeatures, 1, 1,
          l.customWeightType.exists(_.getBitsWidth == 4))
      case other => throw new IllegalArgumentException(s"Not a GEMM layer: $other")
    }

    private def emitGemm(idx: Int, inNode: Int, outNodeId: Int, spec: LayerSpec, inShape: Seq[Int]): Int = {
      val p = paramsByLayer.getOrElse(idx, FoldedLayerParams())
      val fuseRelu = (idx + 1 < modelSpec.length) &&
        modelSpec(idx + 1).isInstanceOf[ReLU] &&
        layerInputs(idx + 1) == Seq(outNodeId) &&
        consumerCounts(outNodeId) == 1
      val effOutNodeId = if (fuseRelu) idx + 2 else outNodeId
      val (isLinear, mTot, nTot, hIn, wIn, hOut, wOut, inC, kH, kW, specW4) = gemmDims(spec, inShape)

      val cChunks     = (inC + macK - 1) / macK
      val totalChunks = kH * kW * cChunks
      val dstRowWords = (nTot + macK - 1) / macK
      val inWords     = shapeToSramWords(inShape, macK)
      val outWords    = mTot * dstRowWords
      val (padTop, padLeft, strideH, strideW) = spec match {
        case c: Conv2D => (c.padTop, c.padLeft, c.stride, c.stride)
        case c: Conv1D => (0, 0, 1, c.stride)
        case _         => (0, 0, 1, 1)
      }
      val wIs4Bit    = specW4 || p.isW4
      val wWordBytes = (macN * macK * (if (wIs4Bit) 4 else elemBits)) / 8
      val maxChunksK = engineCfg.maxChunksK
      val kTiles     = (totalChunks + maxChunksK - 1) / maxChunksK
      val fullMask   = (1 << macK) - 1
      val tailMask   = if (inC % macK == 0) fullMask else (1 << (inC % macK)) - 1
      val biasEn     = gemmHasBias(spec)

      val inRowBytesOv = if (inNode == 0 && inputInDdr && inDense) Some(wIn * inC * (elemBits / 8)) else None
      val bandOpt = if (engineCfg.spatialTiling && spec.isInstanceOf[Conv2D] &&
        (inWords + outWords > sramAWords || (inNode == 0 && inputInDdr))) {
        BandTiling.choose(hIn, wIn, inC, hOut, wOut, nTot, kH, strideH, padTop, sramAWords, macK, wordBytes, axiBytes, inRowBytesOv)
      } else None

      bandOpt match {
        case Some(bt) =>
          val aliasOpt = if (fuseRelu) Some(outNodeId) else None
          val (inDdrBase, inUsePrimary, outDdrOff) = prepareTiledBuffers(inNode, effOutNodeId, aliasOpt, outWords)
          val dstBase = bt.maxBandInWords
          val layerBank = wBankCursor & 1
          val layerDdrOff = allocGemmWeights(nTot, kTiles, totalChunks, wWordBytes)
          var yOut = 0
          while (yOut < hOut) {
            val bh = (hOut - yOut) min bt.tileH
            val bandM = bh * wOut
            val (yInStart, bandHIn, effPadTop) = BandTiling.bandInBounds(yOut, bh, hIn, kH, strideH, padTop)
            passes += DmaSpillPassDesc(false, 0, inDdrBase + yInStart * bt.inRowBytes, bandHIn * bt.inRowWords, inUsePrimary)
            passes += GemmPassDesc(
              bank = layerBank, needLoadW = true, wIs4Bit = wIs4Bit, wDdrOffsetBytes = layerDdrOff,
              mTot = bandM, nTot = nTot, totalChunks = totalChunks, kTiles = kTiles,
              tailMask = tailMask, isLinear = false,
              aBaseWord = 0,
              hIn = bandHIn, wIn = wIn, wOut = wOut, cChunks = cChunks, wordsPerRow = wIn * cChunks,
              kH = kH, kW = kW, strideH = strideH, strideW = strideW, padTop = effPadTop, padLeft = padLeft,
              dstBaseWord = dstBase, dstRowStrideWords = dstRowWords,
              biasEn = biasEn, requantEn = !isFloat, reluEn = fuseRelu, zpOut = p.zpOut,
              srcLayerIdx = idx, inKReal = inC
            )
            passes += DmaSpillPassDesc(true, dstBase, outDdrOff + yOut * bt.outRowBytes, bh * bt.outRowWords, false)
            yOut += bh
          }
          if (fuseRelu) idx + 2 else idx + 1

        case None =>
          val inBase      = ensureLoaded(inNode, Set.empty)
          val dstBase     = allocDst(outWords, effOutNodeId, Set(inNode))
          val layerBank   = wBankCursor & 1
          val layerDdrOff = allocGemmWeights(nTot, kTiles, totalChunks, wWordBytes)
          passes += GemmPassDesc(
            bank = layerBank, needLoadW = true, wIs4Bit = wIs4Bit, wDdrOffsetBytes = layerDdrOff,
            mTot = mTot, nTot = nTot, totalChunks = totalChunks, kTiles = kTiles,
            tailMask = tailMask, isLinear = isLinear,
            aBaseWord = inBase,
            hIn = hIn, wIn = wIn, wOut = wOut, cChunks = cChunks, wordsPerRow = wIn * cChunks,
            kH = kH, kW = kW, strideH = strideH, strideW = strideW, padTop = padTop, padLeft = padLeft,
            dstBaseWord = dstBase, dstRowStrideWords = dstRowWords,
            biasEn = biasEn, requantEn = !isFloat, reluEn = fuseRelu, zpOut = p.zpOut,
            srcLayerIdx = idx, inKReal = inC
          )
          nodeWordAddrs(outNodeId) = dstBase
          if (fuseRelu) {
            arena.aliasNode(effOutNodeId, outNodeId, nodeLastUse(outNodeId))
            nodeWordAddrs(idx + 2) = dstBase
            arena.releaseDead(idx + 1)
            idx + 2
          } else {
            arena.releaseDead(idx)
            idx + 1
          }
      }
    }
  }

  private def planImpl[T <: Data](
    dataType: HardType[T],
    inputShape: Seq[Int],
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]],
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    axiDataWidth: Int,
    accBits: Int,
    logBase: Double,
    hasDdr: Boolean
  ): FoldedPlan = {
    val dt       = dataType()
    val isFloat  = dt.isInstanceOf[FloatML]
    val (expBits, mantBits) = if (isFloat) { val f = dt.asInstanceOf[FloatML]; (f.expBits, f.mantBits) } else (0, 0)
    val elemBits = dt.getBitsWidth
    val macK     = engineCfg.macK
    val axiBytes = axiDataWidth / 8
    val wordBytes = (macK * elemBits) / 8
    require((macK * elemBits) % 8 == 0, s"macK=$macK * elemBits=$elemBits must be byte-aligned")

    val (nodeShapes, nodeLastUse, consumerCounts) = inferShapesAndLiveness(inputShape, modelSpec, layerInputs)
    val budgetWords = (engineCfg.onChipSramBudgetBytes * 2 / 3) / wordBytes
    val inWords     = shapeToSramWords(inputShape, macK)
    val inDense     = inputShape.length == 3 && (inputShape.last % macK != 0)
    val inDenseRowB = if (inDense) inputShape(1) * inputShape(2) * (elemBits / 8) else 0
    val inDenseAlgn = !inDense || (if (wordBytes % 4 == 0) (inDenseRowB % 4 == 0) else (inDenseRowB % axiBytes == 0))
    val sramAWords  = computeSramAWords(modelSpec, layerInputs, nodeShapes, consumerCounts, budgetWords, inWords, inDense, inDenseAlgn, engineCfg.spatialTiling, isFloat, elemBits, macK, wordBytes, axiBytes)
    val inputInDdr  = engineCfg.spatialTiling && inDenseAlgn && (inWords > sramAWords)

    val features = new FeatureAccumulator(inputShape, engineCfg, isFloat, elemBits, accBits, expBits, mantBits, logBase, sramAWords)
    for ((spec, idx) <- modelSpec.zipWithIndex) {
      val inNodes = layerInputs(idx)
      val inShape = nodeShapes(inNodes.head)
      features.recordShapes(inShape, nodeShapes(idx + 1))
      features.scanGemm(spec, paramsByLayer.getOrElse(idx, FoldedLayerParams()))
      if (inNodes.length == 2) features.scanConcat(spec, nodeShapes(inNodes(0)), nodeShapes(inNodes(1)))
      features.scanVectorOrPool(spec, inShape, nodeShapes(idx + 1))
    }

    val scheduler = new PassScheduler(
      modelSpec, layerInputs, nodeShapes, nodeLastUse, consumerCounts, paramsByLayer, engineCfg, isFloat, elemBits, axiBytes, wordBytes, features, sramAWords, inputInDdr, inDense
    )
    scheduler.scheduleAll(inWords)

    val profile = features.buildProfile(expBits, mantBits, scheduler.passes.toSeq, scheduler.spillUsed)
    val basePlan = FoldedPlan(
      inputShape = inputShape,
      inputBaseWord = scheduler.nodeWordAddrs(0),
      inputWords = inWords,
      outputShape = nodeShapes.last,
      outputBaseWord = scheduler.nodeWordAddrs(modelSpec.length),
      outputWords = shapeToSramWords(nodeShapes.last, macK),
      hwProfile = profile,
      passes = scheduler.passes.toSeq,
      totalBlobBytes = scheduler.ddrCursor,
      totalSpillBytes = scheduler.spillCursor,
      inputInDdr = inputInDdr,
      useBramBiasMul = engineCfg.useBramBiasMul.getOrElse(hasDdr && engineCfg.vecLanes == 1)
    )
    resolveInstrLayout(basePlan, engineCfg.streamInstrFromDdr, hasDdr, axiBytes)
  }

  private def resolveInstrLayout(
    basePlan: FoldedPlan,
    overrideOpt: Option[Boolean],
    hasDdr: Boolean,
    axiBytes: Int
  ): FoldedPlan = {
    val useDdrInstr = overrideOpt.getOrElse(hasDdr && basePlan.passes.length > DdrInstrThreshold)
    if (!useDdrInstr || basePlan.passes.isEmpty) return basePlan

    val instrOff = alignUp(basePlan.totalBlobBytes, axiBytes)
    var candidate = basePlan
    var stride = 0
    var bytes = 0
    for (_ <- 0 until 2) {
      val bits = FoldedInstrCodec.totalBits(candidate)
      stride = alignUp((bits + 7) / 8, axiBytes) max axiBytes
      bytes = basePlan.passes.length * stride
      candidate = basePlan.copy(
        totalBlobBytes = instrOff + bytes,
        instrDdrOffsetBytes = instrOff,
        instrBytes = bytes,
        instrStrideBytes = stride,
        streamInstrFromDdr = true
      )
    }
    candidate
  }

  private def isFusedReluAt(
    reluIdx: Int,
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]],
    consumerCounts: Map[Int, Int]
  ): Boolean = {
    reluIdx > 0 &&
    modelSpec(reluIdx).isInstanceOf[ReLU] &&
    layerInputs(reluIdx) == Seq(reluIdx) &&
    consumerCounts(reluIdx) == 1 &&
    (modelSpec(reluIdx - 1) match {
      case _: Conv2D | _: Conv1D | _: Linear => true
      case _                                 => false
    })
  }

  private def minBandWordsForLayer(
    spec: LayerSpec,
    inNodes: Seq[Int],
    nodeShapes: Seq[Seq[Int]],
    shOut: Seq[Int],
    inDense: Boolean,
    inDenseAlgn: Boolean,
    isFloat: Boolean,
    elemBits: Int,
    macK: Int,
    wordBytes: Int,
    axiBytes: Int
  ): Option[Int] = {
    val inNode  = inNodes.head
    val shIn    = nodeShapes(inNode)
    val inRowOv = if (inNode == 0 && inDense && inDenseAlgn) Some(shIn(1) * shIn(2) * (elemBits / 8)) else None
    spec match {
      case c: Conv2D =>
        BandTiling.minBandWords(shIn(0), shIn(1), c.inChannels, shOut(0), shOut(1), c.outChannels, c.kernelSize, c.stride, c.padTop, macK, wordBytes, axiBytes, inRowOv)
      case mp: MaxPool2D =>
        BandTiling.minBandWords(shIn(0), shIn(1), shIn(2), shOut(0), shOut(1), shOut(2), mp.poolSize, mp.stride, 0, macK, wordBytes, axiBytes, inRowOv)
      case ap: AvgPool2D =>
        val isGap = shIn.length == 3 && shOut.length == 3 &&
          shOut(0) == 1 && shOut(1) == 1 && ap.poolSize == shIn(0) && ap.poolSize == shIn(1) &&
          !isFloat && elemBits == 8 && wordBytes == 4 && !(inNode == 0 && inDense)
        if (isGap) {
          val cc = (shOut(2) + macK - 1) / macK
          Some(cc * macK + 2 * cc)
        } else {
          BandTiling.minBandWords(shIn(0), shIn(1), shIn(2), shOut(0), shOut(1), shOut(2), ap.poolSize, ap.stride, 0, macK, wordBytes, axiBytes, inRowOv)
        }
      case cc: Concat =>
        val shA = nodeShapes(inNodes(0))
        val shB = nodeShapes(inNodes(1))
        val effAxis = if (cc.axis < 0) shA.length + cc.axis else cc.axis
        val ccA = (shA.last + macK - 1) / macK
        val ccB = (shB.last + macK - 1) / macK
        val ccO = (shOut.last + macK - 1) / macK
        if (effAxis != 0 && BandTiling.concatRowAligned(ccA, ccB, ccO, wordBytes, axiBytes)) {
          Some(ccA + ccB + ccO)
        } else None
      case _ => None
    }
  }

  private def fullLayerWords(
    spec: LayerSpec,
    inNodes: Seq[Int],
    nodeShapes: Seq[Seq[Int]],
    shOut: Seq[Int],
    macK: Int
  ): Int = {
    val shIn = nodeShapes(inNodes.head)
    spec match {
      case _: Flatten if !(shIn.length == 3 && (shIn(0) * shIn(1) > 1) && (shIn(2) % macK != 0)) =>
        shapeToSramWords(shIn, macK)
      case _: Add | _: Concat =>
        shapeToSramWords(nodeShapes(inNodes(0)), macK) + shapeToSramWords(nodeShapes(inNodes(1)), macK) + shapeToSramWords(shOut, macK)
      case _ =>
        shapeToSramWords(shIn, macK) + shapeToSramWords(shOut, macK)
    }
  }

  private def computeSramAWords(
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]],
    nodeShapes: Seq[Seq[Int]],
    consumerCounts: Map[Int, Int],
    budgetWords: Int,
    inWords: Int,
    inDense: Boolean,
    inDenseAlgn: Boolean,
    spatialTiling: Boolean,
    isFloat: Boolean,
    elemBits: Int,
    macK: Int,
    wordBytes: Int,
    axiBytes: Int
  ): Int = {
    if (!spatialTiling) {
      val maxSingleTensorWords = nodeShapes.map(sh => shapeToSramWords(sh, macK)).max max 16
      val minLayerLiveWords = modelSpec.zipWithIndex.map { case (spec, idx) =>
        val inNodes = layerInputs(idx)
        val inW = spec match {
          case _: Add | _: Concat => shapeToSramWords(nodeShapes(inNodes(0)), macK) + shapeToSramWords(nodeShapes(inNodes(1)), macK)
          case _                  => shapeToSramWords(nodeShapes(inNodes.head), macK)
        }
        inW + shapeToSramWords(nodeShapes(idx + 1), macK)
      }.foldLeft(maxSingleTensorWords * 2)(_ max _)
      return budgetWords max minLayerLiveWords
    }

    val minInput = if (inDense && !inDenseAlgn) inWords else 16
    val minOut   = shapeToSramWords(nodeShapes.last, macK)
    val minLayer = modelSpec.zipWithIndex.collect {
      case (spec, idx) if !isFusedReluAt(idx, modelSpec, layerInputs, consumerCounts) =>
        val inNodes   = layerInputs(idx)
        val shOut     = nodeShapes(idx + 1)
        val fullInOut = fullLayerWords(spec, inNodes, nodeShapes, shOut, macK)
        val bandOpt   = minBandWordsForLayer(spec, inNodes, nodeShapes, shOut, inDense, inDenseAlgn, isFloat, elemBits, macK, wordBytes, axiBytes)
        bandOpt.map(_ min fullInOut).getOrElse(fullInOut)
    }.foldLeft(minInput max minOut)(_ max _)
    budgetWords max minLayer
  }
}
