// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.Target
import spinalML.memory.{DMAWriter, WriteRequest}

/**
 * Spatial per-layer streaming (`EngineMode.Dataflow`) backend wrapped by [[Accelerator]].
 *
 * Hosts [[Sequential]], optional output [[DMAWriter]], and spill-write AXI arbitration.
 */
case class DataflowAcceleratorBackend(
  globalDataType: HardType[Data],
  inputShape: Seq[Int],
  modelSpec: Seq[LayerSpec],
  axiConfig: Axi4Config,
  weightResidencyCSR: Boolean,
  tileHeight: Int,
  temporal: Int,
  inLanes: Int,
  target: Target,
  layerInputs: Seq[Seq[Int]] = Nil
) extends Component with AcceleratorBackend {

  val model: Sequential = Sequential(
    globalDataType, inputShape, modelSpec, axiConfig,
    weightResidency = weightResidencyCSR, tileHeight = tileHeight, temporal = temporal, inLanes = inLanes,
    target = target, layerInputs = layerInputs
  )

  private val spillActive = modelSpec.exists { case s: SpillableGEMM if s.spilling => true; case _ => false }
  if (spillActive) {
    require(axiConfig.idWidth >= 1,
      s"DataflowAcceleratorBackend: axiConfig.idWidth (${axiConfig.idWidth}) leaves no route bit for the spill write arbiter")
  }
  private val dmaWriterCfg = if (spillActive) axiConfig.copy(idWidth = axiConfig.idWidth - 1) else axiConfig

  val dmaWriter: DMAWriter[Data] = DMAWriter(
    dataType = model.finalType,
    shape = model.finalShape,
    inLanes = model.finalLanes,
    axiConfig = dmaWriterCfg
  )

  override val outDataType: HardType[Data] = model.finalType
  override val outShapeEff: Seq[Int]       = model.finalShape
  override val outLanesEff: Int            = model.finalLanes
  override val weightBytesFit: Long        = model.totalWeightBytes.toLong
  override val spillBytesFit: Long         = model.totalSpillBytes.toLong

  private val outLanesAxi   = axiConfig.dataWidth / outDataType.getBitsWidth
  private val totalOutBeats = (outShapeEff.product + outLanesAxi - 1) / outLanesAxi

  val io = AcceleratorBackendIo(outDataType, outLanesEff, axiConfig)
  override def backendIo: AcceleratorBackendIo[Data] = io

  io.axiMaster.ar << model.io.axiMaster.ar
  model.io.axiMaster.r << io.axiMaster.r

  wireAxiWriteChannel()
  wireOutputStream()
  wireStartAndControl()

  private def wireAxiWriteChannel(): Unit = {
    model.io.spillWrite match {
      case Some(spillPort) =>
        val spillWriteArb = Axi4WriteOnlyArbiter(
          axiConfig, 2,
          routeBufferSize = 8, routeBufferLatency = 0,
          routeBufferS2mPipe = false, routeBufferM2sPipe = false
        )
        spillWriteArb.io.inputs(0) <> spillPort
        spillWriteArb.io.inputs(1) <> dmaWriter.io.axiMaster
        io.axiMaster.aw.valid := spillWriteArb.io.output.aw.valid
        io.axiMaster.aw.payload := spillWriteArb.io.output.aw.payload
        spillWriteArb.io.output.aw.ready := io.axiMaster.aw.ready

        io.axiMaster.w.valid := spillWriteArb.io.output.w.valid
        io.axiMaster.w.payload := spillWriteArb.io.output.w.payload
        spillWriteArb.io.output.w.ready := io.axiMaster.w.ready

        spillWriteArb.io.output.b.valid := io.axiMaster.b.valid
        spillWriteArb.io.output.b.payload := io.axiMaster.b.payload
        io.axiMaster.b.ready := spillWriteArb.io.output.b.ready

      case None =>
        when(io.writeToDdr) {
          io.axiMaster.aw.valid := dmaWriter.io.axiMaster.aw.valid
          io.axiMaster.aw.payload := dmaWriter.io.axiMaster.aw.payload
          dmaWriter.io.axiMaster.aw.ready := io.axiMaster.aw.ready

          io.axiMaster.w.valid := dmaWriter.io.axiMaster.w.valid
          io.axiMaster.w.payload := dmaWriter.io.axiMaster.w.payload
          dmaWriter.io.axiMaster.w.ready := io.axiMaster.w.ready

          dmaWriter.io.axiMaster.b.valid := io.axiMaster.b.valid
          dmaWriter.io.axiMaster.b.payload := io.axiMaster.b.payload
          io.axiMaster.b.ready := dmaWriter.io.axiMaster.b.ready
        } otherwise {
          io.axiMaster.aw.valid := False
          io.axiMaster.aw.payload.assignDontCare()
          dmaWriter.io.axiMaster.aw.ready := False

          io.axiMaster.w.valid := False
          io.axiMaster.w.payload.assignDontCare()
          dmaWriter.io.axiMaster.w.ready := False

          io.axiMaster.b.ready := False
          dmaWriter.io.axiMaster.b.valid := False
          dmaWriter.io.axiMaster.b.payload.assignDontCare()
        }
    }
  }

  private def wireOutputStream(): Unit = {
    when(io.writeToDdr) {
      dmaWriter.io.inStream.stream.valid := model.io.outStream.stream.valid
      dmaWriter.io.inStream.stream.payload := model.io.outStream.stream.payload
      model.io.outStream.stream.ready := dmaWriter.io.inStream.stream.ready

      io.outStream.valid := False
      io.outStream.payload.assignDontCare()
    } otherwise {
      io.outStream.valid := model.io.outStream.stream.valid
      io.outStream.payload := model.io.outStream.stream.payload
      model.io.outStream.stream.ready := io.outStream.ready

      dmaWriter.io.inStream.stream.valid := False
      dmaWriter.io.inStream.stream.payload.assignDontCare()
    }
  }

  private def wireStartAndControl(): Unit = {
    val dmaCmd = Stream(WriteRequest(axiConfig.addressWidth))
    dmaCmd.address := io.outBaseAddr
    dmaCmd.length := U(totalOutBeats - 1, 16 bits)

    when(io.writeToDdr) {
      dmaCmd.valid := io.start.valid && model.io.start.ready
      model.io.start.valid := io.start.valid && dmaCmd.ready
      io.start.ready := model.io.start.ready && dmaCmd.ready
    } otherwise {
      dmaCmd.valid := False
      model.io.start.valid := io.start.valid
      io.start.ready := model.io.start.ready
    }
    dmaWriter.io.cmd << dmaCmd

    model.io.imgBaseAddress := io.imgBaseAddr
    model.io.weightsBaseAddress := io.weightBaseAddr
    model.io.spillBaseAddress := io.spillBaseAddr
    model.io.dequantScale.foreach(_ := io.dequantScale)
    model.io.weightResident.foreach(_ := io.weightResident)
    model.io.weightPrefetch.foreach(_ := io.weightPrefetch)
    model.io.weightReload.foreach(_ := io.weightReload)

    io.dmaBusy := dmaWriter.io.busy
    io.dmaDone := dmaWriter.io.done
    io.busy := Mux(io.writeToDdr, model.io.busy || dmaWriter.io.busy, model.io.busy)
    io.done := Mux(io.writeToDdr, dmaWriter.io.done, model.io.done)
  }
}
