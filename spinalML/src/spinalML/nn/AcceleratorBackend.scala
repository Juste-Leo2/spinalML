// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba4.axi.{Axi4, Axi4Config}

/** Uniform hardware control and DMA port exposed by every [[Accelerator]] execution backend. */
case class AcceleratorBackendIo[T <: Data](
  outDataType: HardType[T],
  outLanes: Int,
  axiConfig: Axi4Config
) extends Bundle {
  val start          = slave(Event)
  val imgBaseAddr    = in(UInt(axiConfig.addressWidth bits))
  val weightBaseAddr = in(UInt(axiConfig.addressWidth bits))
  val outBaseAddr    = in(UInt(axiConfig.addressWidth bits))
  val spillBaseAddr  = in(UInt(axiConfig.addressWidth bits))
  val writeToDdr     = in(Bool())
  val dequantScale   = in(Bits(32 bits))
  val weightResident = in(Bool())
  val weightPrefetch = in(Bool())
  val weightReload   = in(Bool())
  val axiMaster      = master(Axi4(axiConfig))
  val outStream      = master(Stream(Vec(outDataType, outLanes)))
  val busy           = out(Bool())
  val done           = out(Bool())
  val dmaBusy        = out(Bool())
  val dmaDone        = out(Bool())
}

/** Backend execution contract implemented by spatial (`Dataflow`) and time-multiplexed (`GemmFolded`) engines. */
trait AcceleratorBackend {
  def outDataType: HardType[Data]
  def outShapeEff: Seq[Int]
  def outLanesEff: Int
  def weightBytesFit: Long
  def spillBytesFit: Long
  def backendIo: AcceleratorBackendIo[Data]
}
