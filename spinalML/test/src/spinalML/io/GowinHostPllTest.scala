// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import org.scalatest.funsuite.AnyFunSuite
import spinal.core._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes.I8
import spinalML.engine.EngineConfig
import spinalML.nn.{Accelerator, Linear, ReLU}

import java.nio.file.{Files, Paths}

class GowinHostPllTest extends AnyFunSuite {

  test("GowinHostPll.solve produces exact validated dividers for 40.5 MHz and 54 MHz from 27 MHz") {
    val p40 = GowinHostPll.solve(BigInt(27000000), BigInt(40500000))
    assert(p40.idivSel == 1)
    assert(p40.fbdivSel == 2)
    assert(p40.odivSel == 16)
    assert(p40.actualOutHz == 40500000L)

    val p54 = GowinHostPll.solve(BigInt(27000000), BigInt(54000000))
    assert(p54.idivSel == 0)
    assert(p54.fbdivSel == 1)
    assert(p54.odivSel == 16)
    assert(p54.actualOutHz == 54000000L)

    assertThrows[IllegalArgumentException] {
      GowinHostPll.solve(BigInt(27000000), BigInt(1000000))
    }
  }

  test("UartSoC elaborates with GowinHostPll at 40.5 MHz without DDR3") {
    val outDir = Files.createTempDirectory("uartsoc_pll_40_5")
    val cfg    = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4)
    val spec   = Seq(Linear(4, 2), ReLU())
    val report = SpinalConfig(targetDirectory = outDir.toString).generateVerilog(
      new UartSoC(
        acceleratorFactory = () => new Accelerator(I8(), Seq(4), spec, axiConfig = cfg, engineConfig = EngineConfig.GemmFolded.tang20kCompact),
        clkFreq            = BigInt(40500000),
        pllInClkFreq       = Some(BigInt(27000000)),
        axiConfig          = cfg
      )
    )
    val vText = new String(Files.readAllBytes(Paths.get(report.generatedSourcesPaths.head)))
    assert(vText.contains("rPLL #("), "Expected Gowin rPLL primitive in UartSoC Verilog")
    assert(vText.contains("rpll_host"), "Expected rpll_host instance name")
    assert(!vText.contains("rpll_inst"), "Host PLL must not collide with DDR3 rpll_inst anchor")
  }

  test("TangPrimer20kDdr3SoC elaborates both 40.5 MHz PLL mode and 27 MHz direct bypass") {
    val axiCfg = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4)
    val spec   = Seq(Linear(4, 2), ReLU())

    val dir40 = Files.createTempDirectory("ddr3soc_pll_40_5")
    val rep40 = SpinalConfig(targetDirectory = dir40.toString).generateVerilog(
      new TangPrimer20kDdr3SoC(
        acceleratorFactory = () => new Accelerator(I8(), Seq(4), spec, axiConfig = axiCfg, engineConfig = EngineConfig.GemmFolded.tang20kCompact),
        clkFreq            = BigInt(27000000),
        socClkFreq         = BigInt(40500000),
        axiConfig          = axiCfg
      )
    )
    val v40 = new String(Files.readAllBytes(Paths.get(rep40.generatedSourcesPaths.head)))
    assert(v40.contains("rpll_host"), "Expected hostPll/rpll_host at 40.5 MHz")
    assert(v40.contains("rpll_inst"), "Expected DDR3 PLL rpll_inst")

    val dir27 = Files.createTempDirectory("ddr3soc_direct_27")
    val rep27 = SpinalConfig(targetDirectory = dir27.toString).generateVerilog(
      new TangPrimer20kDdr3SoC(
        acceleratorFactory = () => new Accelerator(I8(), Seq(4), spec, axiConfig = axiCfg, engineConfig = EngineConfig.GemmFolded.tang20kCompact),
        clkFreq            = BigInt(27000000),
        socClkFreq         = BigInt(27000000),
        axiConfig          = axiCfg
      )
    )
    val v27 = new String(Files.readAllBytes(Paths.get(rep27.generatedSourcesPaths.head)))
    assert(!v27.contains("rpll_host"), "27 MHz bypass must not instantiate rpll_host")
  }
}
