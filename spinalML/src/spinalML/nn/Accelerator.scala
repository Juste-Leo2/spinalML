// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi._
import spinal.lib.bus.amba4.axilite._
import spinalML.tensors.Tensor
import spinalML.memory.DMAWriter
import spinalML.Target
import spinalML.engine.{EngineConfig, EngineMode, FoldedAcceleratorBackend, FoldedLayerParams}

/**
 * Top-level SoC accelerator wrapping either the spatial `Dataflow` backend
 * or the time-multiplexed `GemmFolded` backend behind a unified AXI4-Master + AXI4-Lite CSR shell.
 */
class Accelerator[T <: Data](
  val dataType: HardType[T],
  val inputShape: Seq[Int],
  val modelSpec: Seq[spinalML.nn.LayerSpec] = Nil,
  val axiConfig: Axi4Config,
  val weightResidencyCSR: Boolean = true,
  val tileHeight: Int = -1,
  val temporal: Int = 0,
  val inLanes: Int = 1,
  val target: Target = Target.Simulation,
  val memory: MemorySpec = MemorySpec.default,
  val engineConfig: EngineConfig = EngineConfig.dataflow,
  val foldedParams: Map[Int, FoldedLayerParams] = Map.empty,
  val modelGraph: Option[DagGraph] = None
) extends Component {

  val graph: DagGraph = modelGraph.getOrElse(DagGraph.fromSequential(inputShape, modelSpec))
  private val effLayers: Seq[LayerSpec]   = graph.layers
  private val effInputs: Seq[Seq[Int]]    = graph.layerInputs

  val axiLiteConfig  = AxiLite4Config(addressWidth = 8, dataWidth = 32)
  val globalDataType = dataType.asInstanceOf[HardType[Data]]

  private val isFolded = engineConfig.mode == EngineMode.GemmFolded

  val dataflowBackend: DataflowAcceleratorBackend = if (!isFolded) {
    DataflowAcceleratorBackend(
      globalDataType = globalDataType,
      inputShape = inputShape,
      modelSpec = effLayers,
      axiConfig = axiConfig,
      weightResidencyCSR = weightResidencyCSR,
      tileHeight = tileHeight,
      temporal = temporal,
      inLanes = inLanes,
      target = target,
      layerInputs = effInputs
    )
  } else null

  val foldedBackend: FoldedAcceleratorBackend[Data] = if (isFolded) {
    FoldedAcceleratorBackend(
      dataType = globalDataType,
      inputShape = inputShape,
      modelSpec = effLayers,
      paramsByLayer = foldedParams,
      engineConfig = engineConfig,
      axiConfig = axiConfig,
      layerInputs = effInputs,
      hasDdr = memory.spillBase.isDefined
    )
  } else null

  val backend: AcceleratorBackend = if (!isFolded) dataflowBackend else foldedBackend

  // Exposed for Dataflow spill/formal test probes when EngineMode.Dataflow is active
  def model: Sequential          = if (dataflowBackend != null) dataflowBackend.model else null
  def dmaWriter: DMAWriter[Data] = if (dataflowBackend != null) dataflowBackend.dmaWriter else null

  private val bio           = backend.backendIo
  private val outDataType   = backend.outDataType
  private val outShapeEff   = backend.outShapeEff
  private val outLanesEff   = backend.outLanesEff
  val outLanesAxi           = axiConfig.dataWidth / outDataType.getBitsWidth
  val totalOutBeats         = (outShapeEff.product + outLanesAxi - 1) / outLanesAxi
  val outBytesAcc           = totalOutBeats * (axiConfig.dataWidth / 8)
  val imageBytesAcc         = (globalDataType().getBitsWidth / 8) * inputShape.product

  val io = new Bundle {
    val axiMaster = master(Axi4(axiConfig))
    val ctrlBus   = slave(AxiLite4(axiLiteConfig))
    val outStream = master(Tensor(outDataType, outShapeEff, outLanesEff))
    val busy      = out(Bool())
    val done      = out(Bool())
  }

  require(backend.spillBytesFit == 0 || memory.spillBase.isDefined,
    s"Accelerator: model spills ${backend.spillBytesFit}B but memory.spillBase is empty — " +
      "declare the spill region (MemorySpec spillBase, programmed via CSR 0x34)")
  memory.reportFit(imageBytesAcc.toLong, backend.weightBytesFit, outBytesAcc.toLong, backend.spillBytesFit)

  val ctrlFactory = new AxiLite4SlaveFactory(io.ctrlBus)

  // Output / DMA registers (0x20, 0x24, 0x28)
  val outAddrReg = ctrlFactory.createReadAndWrite(UInt(axiConfig.addressWidth bits), CsrMap.OutAddr, 0) init (0)
  val outCtrlReg = ctrlFactory.createReadAndWrite(UInt(8 bits), CsrMap.OutCtrl, 0) init (0)
  val writeToDdr = outCtrlReg(0)
  ctrlFactory.read(bio.dmaBusy, CsrMap.DmaStatus, 0)
  ctrlFactory.read(bio.dmaDone, CsrMap.DmaStatus, 1)

  // Runtime dequantization scale register (0x30)
  val initialScaleBits: BigInt = {
    modelSpec.collectFirst { case c: Cast if c.runtimeScale => c } match {
      case Some(c) =>
        c.targetType() match {
          case f: spinalML.dtypes.FloatML =>
            spinalML.utils.MathLUTs.floatEncodeFn(f.expBits, f.mantBits)(c.scales.headOption.getOrElse(1.0))
          case _ => BigInt(1)
        }
      case None => BigInt(0)
    }
  }
  val dequantScaleReg = ctrlFactory.createReadAndWrite(Bits(32 bits), CsrMap.DequantScale, 0) init (B(initialScaleBits, 32 bits))

  // Address base registers (0x08, 0x0C, 0x34) & run control (0x00, 0x04, 0x18, 0x1C)
  val startPending = RegInit(False)
  val doneSticky   = RegInit(False)
  ctrlFactory.onWrite(CsrMap.Start) {
    startPending := True
    doneSticky   := False
  }

  val imgAddrReg     = ctrlFactory.createReadAndWrite(UInt(axiConfig.addressWidth bits), CsrMap.ImgBase, 0) init (0)
  val weightsAddrReg = ctrlFactory.createReadAndWrite(UInt(axiConfig.addressWidth bits), CsrMap.WeightBase, 0) init (0)
  val spillAddrReg   = ctrlFactory.createReadAndWrite(UInt(axiConfig.addressWidth bits), CsrMap.SpillBase, 0) init (
    BigInt(memory.spillBase.getOrElse(0L)))
  val runReg    = ctrlFactory.createReadAndWrite(UInt(8 bits), CsrMap.Run, 0) init (0)
  val runActive = runReg(0)

  val tileCntReg      = Reg(UInt(32 bits)) init (0)
  val imgBaseOffset   = Reg(UInt(axiConfig.addressWidth bits)) init (0)
  val outBaseOffset   = Reg(UInt(axiConfig.addressWidth bits)) init (0)
  val spillBaseOffset = Reg(UInt(axiConfig.addressWidth bits)) init (0)

  val startEvent = Event
  startEvent.valid   := startPending
  bio.start.valid    := startEvent.valid
  startEvent.ready   := bio.start.ready
  when(startEvent.fire) {
    startPending := False
  }

  val frameDone = bio.done
  io.busy := bio.busy
  io.done := frameDone

  when(frameDone) {
    tileCntReg := tileCntReg + 1
    doneSticky := True
    when(runActive) {
      startPending  := True
      imgBaseOffset := imgBaseOffset + imageBytesAcc
      when(writeToDdr) {
        outBaseOffset := outBaseOffset + outBytesAcc
      }
    }
  }

  // Host base writes reset auto-advance cursors (winning over same-cycle frameDone)
  ctrlFactory.onWrite(CsrMap.ImgBase)   { imgBaseOffset := 0 }
  ctrlFactory.onWrite(CsrMap.OutAddr)   { outBaseOffset := 0 }
  ctrlFactory.onWrite(CsrMap.SpillBase) { spillBaseOffset := 0 }

  // Status & frame count readbacks (0x04, 0x18)
  ctrlFactory.read(Mux(writeToDdr, doneSticky, io.outStream.stream.valid), CsrMap.Status, 0)
  ctrlFactory.read(io.busy, CsrMap.Status, 1)
  ctrlFactory.read(runActive, CsrMap.Status, 2)
  ctrlFactory.read(tileCntReg, CsrMap.TileCnt, 0)

  // Uniform backend datapath & CSR wiring
  io.axiMaster <> bio.axiMaster
  io.outStream.stream << bio.outStream
  bio.imgBaseAddr    := imgAddrReg + imgBaseOffset
  bio.weightBaseAddr := weightsAddrReg
  bio.outBaseAddr    := outAddrReg + outBaseOffset
  bio.spillBaseAddr  := spillAddrReg + spillBaseOffset
  bio.writeToDdr     := writeToDdr
  bio.dequantScale   := dequantScaleReg

  // Weight-residency run-mode control plane (0x10 MODE, 0x14 RELOAD)
  if (weightResidencyCSR) {
    val runModeReg = ctrlFactory.createReadAndWrite(UInt(8 bits), CsrMap.Mode, 0) init (0)
    val reloadShot = RegInit(False)
    ctrlFactory.onWrite(CsrMap.Reload) { reloadShot := True }
    when(reloadShot) { reloadShot := False }
    bio.weightResident := runModeReg(0)
    bio.weightPrefetch := runModeReg(1)
    bio.weightReload   := reloadShot
  } else {
    bio.weightResident := False
    bio.weightPrefetch := False
    bio.weightReload   := False
  }
}
