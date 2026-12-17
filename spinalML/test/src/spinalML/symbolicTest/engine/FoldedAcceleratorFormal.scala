// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.symbolicTest.engine

import spinal.core._
import spinal.core.formal._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes.I8
import spinalML.engine.{EngineConfig, EngineMode, FoldedLayerParams}
import spinalML.nn.{Accelerator, Conv2D}

/**
 * Formal verification of [[Accelerator]] under `EngineMode.GemmFolded`:
 * verifies CSR control contracts (`START`, `RUN`, `TILE_CNT`, `busy` liveness) and
 * strict read-only AXI4 write-suppression when `writeToDdr` is deasserted.
 */
class FoldedAcceleratorFormal extends Component {
  val axiConfig = Axi4Config(addressWidth = 32, dataWidth = 32, idWidth = 4)
  val engConfig = EngineConfig(
    mode = EngineMode.GemmFolded,
    macN = 1,
    macK = 4,
    vecLanes = 1,
    tileMax = (4, 4, 8),
    onChipSramBudgetBytes = 1024
  )
  val spec = Seq(Conv2D(inChannels = 1, outChannels = 1, kernelSize = 1))
  val params = Map(
    0 -> FoldedLayerParams(weightsInt = Seq(1), biasesInt = Seq(0), scaleMuls = Seq(1), shift = 0)
  )

  val dut = FormalDut(new Accelerator(
    dataType = I8(),
    inputShape = Seq(1, 1, 1),
    modelSpec = spec,
    axiConfig = axiConfig,
    engineConfig = engConfig,
    foldedParams = params
  ))

  anyseq(dut.io.ctrlBus.aw.valid)
  anyseq(dut.io.ctrlBus.aw.payload.addr)
  dut.io.ctrlBus.aw.payload.prot := 0
  anyseq(dut.io.ctrlBus.w.valid)
  anyseq(dut.io.ctrlBus.w.payload.data)
  dut.io.ctrlBus.w.payload.strb := 0xF
  anyseq(dut.io.ctrlBus.b.ready)
  anyseq(dut.io.ctrlBus.ar.valid)
  anyseq(dut.io.ctrlBus.ar.payload.addr)
  dut.io.ctrlBus.ar.payload.prot := 0
  anyseq(dut.io.ctrlBus.r.ready)

  anyseq(dut.io.axiMaster.ar.ready)
  anyseq(dut.io.axiMaster.r.valid)
  anyseq(dut.io.axiMaster.r.payload.last)
  dut.io.axiMaster.r.payload.data := 0
  dut.io.axiMaster.r.payload.resp := 0
  dut.io.axiMaster.r.payload.id   := 0

  dut.io.axiMaster.aw.ready := False
  dut.io.axiMaster.w.ready  := False
  dut.io.axiMaster.b.valid  := False
  dut.io.axiMaster.b.payload.assignDontCare()
  anyseq(dut.io.outStream.stream.ready)

  assumeInitial(clockDomain.isResetActive)

  when(pastValid() && past(dut.io.ctrlBus.aw.valid) && !past(dut.io.ctrlBus.aw.ready)) {
    assume(dut.io.ctrlBus.aw.valid)
    assume(dut.io.ctrlBus.aw.payload.addr === past(dut.io.ctrlBus.aw.payload.addr))
  }
  when(pastValid() && past(dut.io.ctrlBus.w.valid) && !past(dut.io.ctrlBus.w.ready)) {
    assume(dut.io.ctrlBus.w.valid)
    assume(dut.io.ctrlBus.w.payload.data === past(dut.io.ctrlBus.w.payload.data))
  }

  val startPending   = dut.startPending.pull()
  val runActive      = dut.runActive.pull()
  val tileCntReg     = dut.tileCntReg.pull()
  val imgBaseOffset  = dut.imgBaseOffset.pull()
  val frameDone      = dut.frameDone.pull()
  val startEventFire = dut.startEvent.fire.pull()
  val writeToDdr     = dut.writeToDdr.pull()
  val backendBusy    = dut.io.busy

  // Restrict to non-DDR write-back mode (non-spilling model must never write DDR)
  assume(!writeToDdr)

  when(!writeToDdr) {
    assert(dut.io.axiMaster.aw.valid === False)
    assert(dut.io.axiMaster.w.valid === False)
    assert(dut.io.axiMaster.b.ready === False)
  }

  when(pastValid() && past(startEventFire)) {
    assert(!startPending)
    assert(backendBusy)
  }

  when(pastValid() && past(frameDone)) {
    assert(tileCntReg === past(tileCntReg) + 1)
  }
  when(pastValid() && !past(frameDone)) {
    assert(tileCntReg === past(tileCntReg))
  }

  when(pastValid() && past(frameDone) && past(runActive)) {
    assert(startPending)
    assert(imgBaseOffset === past(imgBaseOffset) + dut.imageBytesAcc)
  }
  when(pastValid() && past(frameDone) && !past(runActive)) {
    assert(imgBaseOffset === past(imgBaseOffset))
  }

  when(pastValid() && past(dut.io.outStream.stream.valid) && !past(dut.io.outStream.stream.ready)) {
    assert(dut.io.outStream.stream.valid)
    assert(dut.io.outStream.stream.payload === past(dut.io.outStream.stream.payload))
  }

  cover(startEventFire)
  cover(runActive)
}

object FoldedAcceleratorFormal {
  def main(args: Array[String]): Unit = {
    FormalConfig
      .withSymbiYosys
      .withBMC(6)
      .withTimeout(120)
      .withDebug
      .withEngies(List(SmtBmc(solver = SmtBmcSolver.cvc4)))
      .workspacePath("formal")
      .doVerify(new FoldedAcceleratorFormal, "folded_accelerator_formal")
  }
}
