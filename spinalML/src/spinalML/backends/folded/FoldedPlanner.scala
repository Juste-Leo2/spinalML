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
  totalSpillBytes: Int = 0
) {
  /** Pack all trained weights, biases, scale multipliers, and LayerNorm parameters into a DDR-ready byte blob. */
  def buildWeightBlob(paramsByLayer: Map[Int, FoldedLayerParams], axiDataWidth: Int): Array[Byte] =
    FoldedWeightPacker.pack(hwProfile, passes, totalBlobBytes, paramsByLayer, axiDataWidth)
}

/**
 * Elaboration-time planner compiling declarative `Seq[LayerSpec]` + `EngineConfig`
 * into tiled, memory-allocated [[FoldedPlan]] instructions.
 */
object FoldedPlanner {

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
    layerInputs: Seq[Seq[Int]] = Nil
  ): FoldedPlan = {
    require(engineCfg.mode == EngineMode.GemmFolded, "FoldedPlanner requires EngineMode.GemmFolded")
    val effInputs = if (layerInputs.nonEmpty) layerInputs else DagGraph.fromSequential(inputShape, modelSpec).layerInputs

    val prevGlobal = GlobalData.get
    if (prevGlobal == null) GlobalData.reset(SpinalConfig())
    try {
      planImpl(dataType, inputShape, modelSpec, effInputs, paramsByLayer, engineCfg, axiDataWidth, accBits, logBase)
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
    var maxHIn      = inputShape.headOption.getOrElse(1)
    var maxWIn      = if (inputShape.length >= 2) inputShape(1) else 1
    var maxHOut     = maxHIn
    var maxWOut     = maxWIn
    var maxCChunks  = 4
    var maxKH       = 1
    var maxKW       = 1
    var maxPadTop   = 2
    var maxPadLeft  = 2
    var maxRowElems = engineCfg.vecLanes
    var maxRows     = 1

    private val macK = engineCfg.macK
    private val vecLanes = engineCfg.vecLanes

    def recordShapes(shIn: Seq[Int], shOut: Seq[Int]): Unit = {
      if (shIn.length >= 2) { maxHIn = maxHIn max shIn(0); maxWIn = maxWIn max shIn(1) }
      if (shOut.length >= 2) { maxHOut = maxHOut max shOut(0); maxWOut = maxWOut max shOut(1) }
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
        val w4 = c.customWeightType.exists(_.getBitsWidth == 4) || p.isW4
        recordGemmParams(c.inChannels, c.outChannels, w4, c.hasBias)
        maxBias = maxBias max (c.outChannels min engineCfg.maxTileN)
      case c: Conv1D =>
        maxKW = maxKW max c.kernelSize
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
      case p: AvgPool2D   => recordPool(p.poolSize, p.poolSize, ReduceOpKind.Sum)
      case p: MaxPool1D   => recordPool(1, p.poolSize, ReduceOpKind.Max)
      case p: AvgPool1D   => recordPool(1, p.poolSize, ReduceOpKind.Sum)
      case _: Sigmoid     => sfuFuncs += SfuFunc.Sigmoid; recordFlatRows(shOut)
      case _: Tanh        => sfuFuncs += SfuFunc.Tanh; recordFlatRows(shOut)
      case _: Softmax     => recordSoftmax(shIn)
      case l: LayerNorm1D => recordLayerNorm(shIn, l.features)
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

    def buildProfile(expBits: Int, mantBits: Int, passes: Seq[FoldedPassDesc], spillUsed: Boolean): FoldedHwProfile = {
      val effAluOps   = if (aluOps.nonEmpty) aluOps.toSeq else Seq(VecAluOp.Add)
      val effSfuFuncs = if (sfuFuncs.nonEmpty) sfuFuncs.toSeq else Seq(SfuFunc.Exp)
      val effRedOps   = if (reduceOps.nonEmpty) reduceOps.toSeq else Seq(ReduceOpKind.Max)
      val needVpu = passes.exists {
        case _: VpuAluPassDesc | _: VpuSfuPassDesc | _: Pool2dPassDesc | _: RowNormPassDesc => true
        case _ => false
      }
      val wStorageBits = if (needW4 && !anyW8 && !isFloat) 4 else elemBits

      val addrCfg = AddrGen2DConfig(
        maxHIn = maxHIn max 2, maxWIn = maxWIn max 2,
        maxHOut = maxHOut max 2, maxWOut = maxWOut max 2,
        maxCChunks = maxCChunks max 2, maxKernelH = maxKH max 2, maxKernelW = maxKW max 2,
        maxStrideH = 4, maxStrideW = 4, maxPadTop = maxPadTop, maxPadLeft = maxPadLeft, maxMemDepth = sramAWords
      )
      val pqCfg = PostQuantConfig(
        vecLanes = vecLanes, macK = macK, accBits = accBits, outElemBits = elemBits,
        multBits = 18, maxShiftBits = 6,
        enableBias = needBias || !engineCfg.pruneUnusedOps,
        enableRequant = needRequant || !engineCfg.pruneUnusedOps,
        enableRelu = needRelu || !engineCfg.pruneUnusedOps,
        enableZeroPointOut = false, outFmts = Seq(QuantFmt.I8), rounding = engineCfg.rounding
      )
      val vecCfg = VectorSfuCoreConfig(
        vecLanes = vecLanes, maxRowElems = maxRowElems, maxRows = maxRows max 2, maxLogWindow = 8,
        enabledAluOps = effAluOps, enabledSfuFuncs = effSfuFuncs, enabledReduceKinds = effRedOps,
        enableSoftmax = enSoftmax || !engineCfg.pruneUnusedOps,
        enableLayerNorm = enLayerNorm || !engineCfg.pruneUnusedOps,
        logBase = logBase, rounding = engineCfg.rounding, dspConfig = engineCfg.dspConfig
      )
      FoldedHwProfile(
        engineCfg = engineCfg, elemBits = elemBits, accBits = accBits,
        isFloat = isFloat, expBits = expBits, mantBits = mantBits, wStorageBits = wStorageBits,
        sramAWords = sramAWords, maxBiasEntries = maxBias, maxRowElems = maxRowElems, maxRows = maxRows,
        maxLogWindow = 8, addrCfg = addrCfg, postQuantCfg = pqCfg, vecCfg = vecCfg,
        needW4 = needW4, needVpu = needVpu, needPool2d = needPool2d, needCompact = needCompact,
        needSpillDma = spillUsed, needBiasScaleLoad = needBias || needRequant, needLnParamLoad = enLayerNorm
      )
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
    sramAWords: Int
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
      nodeWordAddrs(0) = arena.allocOrSpill(inputWords, nodeId = 0, nodeLastUse(0), Set.empty, (_, _, _) => ())
      var idx = 0
      while (idx < modelSpec.length) {
        idx = scheduleOne(idx)
      }
      ensureLoaded(modelSpec.length, Set.empty)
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
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = false, avgShift = 0, hIn = inShape(0), wIn = inShape(1), hOut = outShape(0), wOut = outShape(1), kH = mp.poolSize, kW = mp.poolSize, stride = mp.stride); idx + 1
        case ap: AvgPool2D =>
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = true, avgShift = log2Up(ap.poolSize * ap.poolSize), hIn = inShape(0), wIn = inShape(1), hOut = outShape(0), wOut = outShape(1), kH = ap.poolSize, kW = ap.poolSize, stride = ap.stride); idx + 1
        case mp: MaxPool1D =>
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = false, avgShift = 0, hIn = 1, wIn = inShape(0), hOut = 1, wOut = outShape(0), kH = 1, kW = mp.poolSize, stride = mp.stride); idx + 1
        case ap: AvgPool1D =>
          emitPool(idx, inNode, outNodeId, inShape, outShape, isAvg = true, avgShift = log2Up(ap.poolSize), hIn = 1, wIn = inShape(0), hOut = 1, wOut = outShape(0), kH = 1, kW = ap.poolSize, stride = ap.stride); idx + 1
        case _: Add =>
          val a = inNodes(0)
          val b = inNodes(1)
          ensureLoaded(a, Set(b))
          ensureLoaded(b, Set(a))
          val dstB = allocDst(shapeToSramWords(outShape, macK), outNodeId, Set(a, b))
          passes += VpuAluPassDesc(VecAluOp.Add, nodeWordAddrs(a), nodeWordAddrs(b), dstB, shapeToSramWords(outShape, macK), outShape.product, 0)
          nodeWordAddrs(outNodeId) = dstB; arena.releaseDead(idx); idx + 1
        case cc: Concat =>
          val a = inNodes(0)
          val b = inNodes(1)
          val shA = nodeShapes(a)
          val shB = nodeShapes(b)
          val effAxis = if (cc.axis < 0) shA.length + cc.axis else cc.axis
          ensureLoaded(a, Set(b))
          ensureLoaded(b, Set(a))
          val dstB = allocDst(shapeToSramWords(outShape, macK), outNodeId, Set(a, b))
          if (effAxis == 0) {
            passes += ConcatPassDesc(
              isChannelAxis = false,
              srcABaseWord = nodeWordAddrs(a),
              srcBBaseWord = nodeWordAddrs(b),
              dstBaseWord = dstB,
              countA = shapeToSramWords(shA, macK),
              countB = shapeToSramWords(shB, macK),
              cChunksA = 1,
              chA = 1,
              chB = 1
            )
          } else {
            val numRows = if (shA.length >= 2) shA.dropRight(1).product else 1
            val chA = shA.last
            val chB = shB.last
            val cChunksA = (chA + macK - 1) / macK
            val cChunksB = (chB + macK - 1) / macK
            passes += ConcatPassDesc(
              isChannelAxis = true,
              srcABaseWord = nodeWordAddrs(a),
              srcBBaseWord = nodeWordAddrs(b),
              dstBaseWord = dstB,
              countA = numRows,
              countB = cChunksB,
              cChunksA = cChunksA,
              chA = chA,
              chB = chB
            )
          }
          nodeWordAddrs(outNodeId) = dstB; arena.releaseDead(idx); idx + 1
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
      isAvg: Boolean, avgShift: Int, hIn: Int, wIn: Int, hOut: Int, wOut: Int, kH: Int, kW: Int, stride: Int
    ): Unit = {
      val ch   = outShape.last
      val cc   = (ch + macK - 1) / macK
      val inB  = ensureLoaded(inNode, Set.empty)
      val dstW = shapeToSramWords(outShape, macK)
      val dstB = allocDst(dstW, outNodeId, Set(inNode))
      passes += Pool2dPassDesc(isAvg, avgShift, inB, hIn, wIn, cc, dstB, hOut, wOut, kH, kW, stride)
      nodeWordAddrs(outNodeId) = dstB
      arena.releaseDead(idx)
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
      passes += RowNormPassDesc(isLayerNorm, nodeWordAddrs(inNode), dstB, rows, cols, log2Up(cols), paramOff, paramBeats, idx)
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
      val (isLinear, mTot, nTot, hIn, wIn, _, wOut, inC, kH, kW, specW4) = gemmDims(spec, inShape)

      val cChunks     = (inC + macK - 1) / macK
      val totalChunks = kH * kW * cChunks
      val dstRowWords = (nTot + macK - 1) / macK
      val inBase      = ensureLoaded(inNode, Set.empty)
      val dstBase     = allocDst(mTot * dstRowWords, effOutNodeId, Set(inNode))

      val wIs4Bit    = specW4 || p.isW4
      val wWordBytes = (macN * macK * (if (wIs4Bit) 4 else elemBits)) / 8
      val maxChunksK = engineCfg.maxChunksK
      val kTiles     = (totalChunks + maxChunksK - 1) / maxChunksK
      val fullMask   = (1 << macK) - 1
      val tailMask   = if (inC % macK == 0) fullMask else (1 << (inC % macK)) - 1
      val biasEn     = gemmHasBias(spec)

      val layerBank   = wBankCursor & 1
      val layerDdrOff = ddrCursor
      for (nStart <- 0 until nTot by engineCfg.maxTileN; mStart <- 0 until mTot by engineCfg.maxTileM; kt <- 0 until kTiles) {
        val curN       = (nTot - nStart) min engineCfg.maxTileN
        val kOff       = kt * maxChunksK
        val curChunks  = (totalChunks - kOff) min maxChunksK
        val wWordsTile = ((curN + macN - 1) / macN) * curChunks
        val wTotalB    = alignUp(wWordsTile * wWordBytes, axiBytes) + alignUp(curN * 8, axiBytes)
        ddrCursor += wTotalB
        wBankCursor += 1
      }

      val (padTop, padLeft) = spec match {
        case c: Conv2D => (c.padTop, c.padLeft)
        case _         => (0, 0)
      }
      passes += GemmPassDesc(
        bank = layerBank, needLoadW = true, wIs4Bit = wIs4Bit, wDdrOffsetBytes = layerDdrOff,
        mTot = mTot, nTot = nTot, totalChunks = totalChunks, kTiles = kTiles,
        tailMask = tailMask, isLinear = isLinear,
        aBaseWord = inBase,
        hIn = hIn, wIn = wIn, wOut = wOut, cChunks = cChunks, wordsPerRow = wIn * cChunks,
        kH = kH, kW = kW, strideH = 1, strideW = 1, padTop = padTop, padLeft = padLeft,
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

  private def planImpl[T <: Data](
    dataType: HardType[T],
    inputShape: Seq[Int],
    modelSpec: Seq[LayerSpec],
    layerInputs: Seq[Seq[Int]],
    paramsByLayer: Map[Int, FoldedLayerParams],
    engineCfg: EngineConfig,
    axiDataWidth: Int,
    accBits: Int,
    logBase: Double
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
    val maxSingleTensorWords = nodeShapes.map(sh => shapeToSramWords(sh, macK)).max max 16
    val minLayerLiveWords = modelSpec.zipWithIndex.map { case (spec, idx) =>
      val inNodes = layerInputs(idx)
      val inW = spec match {
        case _: Add | _: Concat => shapeToSramWords(nodeShapes(inNodes(0)), macK) + shapeToSramWords(nodeShapes(inNodes(1)), macK)
        case _                  => shapeToSramWords(nodeShapes(inNodes.head), macK)
      }
      inW + shapeToSramWords(nodeShapes(idx + 1), macK)
    }.foldLeft(maxSingleTensorWords * 2)(_ max _)
    val sramAWords = budgetWords max minLayerLiveWords

    val features = new FeatureAccumulator(inputShape, engineCfg, isFloat, elemBits, accBits, logBase, sramAWords)
    for ((spec, idx) <- modelSpec.zipWithIndex) {
      val inNodes = layerInputs(idx)
      val inShape = nodeShapes(inNodes.head)
      features.recordShapes(inShape, nodeShapes(idx + 1))
      features.scanGemm(spec, paramsByLayer.getOrElse(idx, FoldedLayerParams()))
      if (inNodes.length == 2) features.scanConcat(spec, nodeShapes(inNodes(0)), nodeShapes(inNodes(1)))
      features.scanVectorOrPool(spec, inShape, nodeShapes(idx + 1))
    }

    val scheduler = new PassScheduler(
      modelSpec, layerInputs, nodeShapes, nodeLastUse, consumerCounts, paramsByLayer, engineCfg, isFloat, elemBits, axiBytes, wordBytes, features, sramAWords
    )
    val inWords = shapeToSramWords(inputShape, macK)
    scheduler.scheduleAll(inWords)

    val profile = features.buildProfile(expBits, mantBits, scheduler.passes.toSeq, scheduler.spillUsed)
    FoldedPlan(
      inputShape = inputShape,
      inputBaseWord = scheduler.nodeWordAddrs(0),
      inputWords = inWords,
      outputShape = nodeShapes.last,
      outputBaseWord = scheduler.nodeWordAddrs(modelSpec.length),
      outputWords = shapeToSramWords(nodeShapes.last, macK),
      hwProfile = profile,
      passes = scheduler.passes.toSeq,
      totalBlobBytes = scheduler.ddrCursor,
      totalSpillBytes = scheduler.spillCursor
    )
  }
}
