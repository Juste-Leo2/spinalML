// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.engine

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinalML.dtypes.FloatML
import spinalML.nn.LayerSpec

/**
 * Isolated `EngineMode.GemmFolded` execution backend wrapped by [[spinalML.nn.Accelerator]].
 *
 * Keeps all folded planning, DDR weight/input streaming, and 1-lane `outStream`
 * serialization out of the legacy `Sequential` / `DMAWriter` path so neither
 * implementation entangles the other.
 */
case class FoldedAcceleratorBackend[T <: Data](
  dataType: HardType[T],
  inputShape: Seq[Int],
  modelSpec: Seq[LayerSpec],
  paramsByLayer: Map[Int, FoldedLayerParams],
  engineConfig: EngineConfig,
  axiConfig: Axi4Config,
  accBits: Int = 32
) extends Component {

  val plan: FoldedPlan = FoldedPlanner.plan(
    dataType = dataType,
    inputShape = inputShape,
    modelSpec = modelSpec,
    paramsByLayer = paramsByLayer,
    engineCfg = engineConfig,
    axiDataWidth = axiConfig.dataWidth,
    accBits = accBits
  )

  private val prof          = plan.hwProfile
  private val macK          = engineConfig.macK
  private val elemBits      = prof.elemBits
  private val totalOutElems = plan.outputShape.product

  val accType: HardType[Data] =
    if (prof.isFloat) HardType(FloatML(prof.expBits, prof.mantBits)).asInstanceOf[HardType[Data]]
    else HardType(SInt(accBits bits)).asInstanceOf[HardType[Data]]

  val io = new Bundle {
    val start          = spinal.core.in(Bool())
    val imgBaseAddr    = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val weightBaseAddr = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val outBaseAddr    = spinal.core.in(UInt(axiConfig.addressWidth bits))
    val writeToDdr     = spinal.core.in(Bool())
    val axiMaster      = master(Axi4(axiConfig))
    val outStream      = master(Stream(Vec(dataType, 1)))
    val busy           = spinal.core.out(Bool())
    val done           = spinal.core.out(Bool())
  }

  val engine = GemmFoldedEngine(
    dataType = dataType.asInstanceOf[HardType[Data]],
    accType = accType,
    plan = plan,
    axiConfig = axiConfig
  )

  engine.io.start         := io.start
  engine.io.inputDdrAddr  := io.imgBaseAddr
  engine.io.weightDdrAddr := io.weightBaseAddr
  engine.io.outputDdrAddr := io.outBaseAddr
  engine.io.writeToDdr    := io.writeToDdr
  engine.io.loadFromDdr   := True
  engine.io.inStream.valid := False
  engine.io.inStream.payload.foreach(_ := B(0, elemBits bits))
  io.axiMaster <> engine.io.axiMaster

  // Serialize macK-wide engine output words into 1-lane Tensor beats and
  // discard any trailing padding lanes past `totalOutElems`, keeping
  // UartSoC / UniversalTestHarness / CSR RUN multi-frame coherence exact.
  val outHoldBuf    = Vec(Reg(Bits(elemBits bits)) init (0), macK)
  val outHoldValid  = RegInit(False)
  val outLaneIdx    = Reg(UInt(log2Up(macK max 2) bits)) init (0)
  val outElemIdx    = Reg(UInt(log2Up(totalOutElems + 1) bits)) init (0)
  val streamDoneReg = RegInit(False)
  streamDoneReg := False

  when(io.start && !engine.io.busy && !outHoldValid) {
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

  io.busy := engine.io.busy || outHoldValid
  io.done := Mux(io.writeToDdr, engine.io.done, streamDoneReg)
}
