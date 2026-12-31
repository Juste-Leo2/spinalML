// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.dtypes.FloatML
import spinalML.nn.{AcceleratorBackend, AcceleratorBackendIo, LayerSpec}

/**
 * Time-multiplexed (`EngineMode.GemmFolded`) execution backend wrapped by [[spinalML.nn.Accelerator]].
 *
 * Hosts [[GemmFoldedEngine]], elaborates the tiled [[FoldedPlan]], and serializes `macK`-wide
 * engine outputs into a 1-lane stream while trimming trailing padding lanes.
 */
case class FoldedAcceleratorBackend[T <: Data](
  dataType: HardType[T],
  inputShape: Seq[Int],
  modelSpec: Seq[LayerSpec],
  paramsByLayer: Map[Int, FoldedLayerParams],
  engineConfig: EngineConfig,
  axiConfig: Axi4Config,
  accBits: Int = 32,
  layerInputs: Seq[Seq[Int]] = Nil,
  hasDdr: Boolean = false
) extends Component with AcceleratorBackend {

  val plan: FoldedPlan = FoldedPlanner.plan(
    dataType = dataType,
    inputShape = inputShape,
    modelSpec = modelSpec,
    paramsByLayer = paramsByLayer,
    engineCfg = engineConfig,
    axiDataWidth = axiConfig.dataWidth,
    accBits = accBits,
    layerInputs = layerInputs,
    hasDdr = hasDdr
  )

  private val prof          = plan.hwProfile
  private val macK          = engineConfig.macK
  private val elemBits      = prof.elemBits
  private val totalOutElems = plan.outputShape.product

  val accType: HardType[Data] =
    if (prof.isFloat) HardType(FloatML(prof.expBits, prof.mantBits)).asInstanceOf[HardType[Data]]
    else HardType(SInt(accBits bits)).asInstanceOf[HardType[Data]]

  override val outDataType: HardType[Data] = dataType.asInstanceOf[HardType[Data]]
  override val outShapeEff: Seq[Int]       = plan.outputShape
  override val outLanesEff: Int            = 1
  override val weightBytesFit: Long        = plan.totalBlobBytes.toLong
  override val spillBytesFit: Long         = plan.totalSpillBytes.toLong

  val io = AcceleratorBackendIo(outDataType, outLanesEff, axiConfig)
  override def backendIo: AcceleratorBackendIo[Data] = io

  val engine = GemmFoldedEngine(
    dataType = dataType.asInstanceOf[HardType[Data]],
    accType = accType,
    plan = plan,
    axiConfig = axiConfig
  )

  // Serialize macK-wide engine words into 1-lane beats and drop trailing padding past totalOutElems
  val outHoldBuf    = Vec(Reg(Bits(elemBits bits)) init (0), macK)
  val outHoldValid  = RegInit(False)
  val outLaneIdx    = Reg(UInt(log2Up(macK max 2) bits)) init (0)
  val outElemIdx    = Reg(UInt(log2Up(totalOutElems + 1) bits)) init (0)
  val streamDoneReg = RegInit(False)
  streamDoneReg := False

  val backendBusy = engine.io.busy || outHoldValid
  io.start.ready := !backendBusy

  engine.io.start          := io.start.fire
  engine.io.inputDdrAddr   := io.imgBaseAddr
  engine.io.weightDdrAddr  := io.weightBaseAddr
  engine.io.outputDdrAddr  := io.outBaseAddr
  engine.io.spillDdrAddr   := io.spillBaseAddr
  engine.io.writeToDdr     := io.writeToDdr
  engine.io.loadFromDdr    := True
  engine.io.inStream.valid := False
  engine.io.inStream.payload.foreach(_ := B(0, elemBits bits))
  io.axiMaster <> engine.io.axiMaster

  when(io.start.fire) {
    outElemIdx := 0
    outLaneIdx := 0
  }

  engine.io.outStream.ready := !outHoldValid
  when(engine.io.outStream.fire) {
    outHoldBuf   := engine.io.outStream.payload
    outHoldValid := True
    outLaneIdx   := 0
  }

  val hasValidOut = outHoldValid && (outElemIdx < U(totalOutElems))
  io.outStream.valid := hasValidOut
  io.outStream.payload(0).assignFromBits(outHoldBuf(outLaneIdx.resized))

  when(io.outStream.fire) {
    val isLastElem = outElemIdx === U(totalOutElems - 1)
    val isLastLane = outLaneIdx === U(macK - 1)
    outElemIdx := Mux(isLastElem, U(0, outElemIdx.getWidth bits), outElemIdx + 1)
    when(isLastElem) {
      streamDoneReg := True
      outHoldValid  := False
      outLaneIdx    := 0
    } elsewhen (isLastLane) {
      outHoldValid := False
      outLaneIdx   := 0
    } otherwise {
      outLaneIdx := outLaneIdx + 1
    }
  }

  io.busy    := backendBusy
  io.done    := Mux(io.writeToDdr, engine.io.done, streamDoneReg)
  io.dmaBusy := io.writeToDdr && backendBusy
  io.dmaDone := io.writeToDdr && io.done
}
