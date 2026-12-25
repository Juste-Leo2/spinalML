# Architecture Separation Gaps (Core / FPGA / DDR / ASIC)

Snapshot of the concrete separation boundaries and remaining coupling points observed in the codebase, to guide future board ports and ASIC work without breaking Layer 1 portability.

---

## 1. Where the DDR3 Boundary Actually Sits

`spinalML/src/spinalML/memory/ddr3/` is **not** a generic multi-vendor DRAM controller; it is the self-contained Gowin GW2A / Tang Primer 20K DDR3 subsystem (`package ddr3`), internally split into:
- `config/` (`Ddr3Config`, `Ddr3Types`): DDR3-800 timings and Tang Primer 20K pin bundle (`Ddr3Pins`).
- `core/` (`Ddr3ControllerCore`, `Ddr3Calibration`, `Ddr3Controller`): controller FSM, refresh, and write-leveling / read-delay calibration — coupled to Gowin PHY controls (`Ddr3CorePhyIo`: `wstep`, `rloadn`/`rmove`/`rdir`, `rclkpos`/`rclksel`, `rburst`), instantiating `GowinDdr3Phy`.
- `phy/` (`GowinDdr3Phy.scala`, `GowinPrimitives.scala`): Gowin `DLL`, `DQS`, `OSER8_MEM`, `IDES8_MEM`, `OSER8`, `IOBUF`, and `rPLL` blackboxes.
- `burst/` (`Ddr3BurstBridge`, `Ddr3Lite`, `DistLowLatencyFifo`): 128-bit `DdrBurstPort` bridge.
- `board/` (`TangPrimer20kDdr3.scala`): `Gowin_rPLL` + POR + `Ddr3Lite`.

The **vendor-agnostic** boundary sits outside `memory/ddr3/`:
- [`MemoryAdapter.scala`](../spinalML/src/spinalML/memory/MemoryAdapter.scala) (`MemoryKind.OnChip`, `ExternalDram`, `AsicSram`) and [`BramAdapter.scala`](../spinalML/src/spinalML/memory/BramAdapter.scala) / [`SramAsicAdapter.scala`](../spinalML/src/spinalML/memory/SramAsicAdapter.scala).
- [`DdrAdapter.scala`](../spinalML/src/spinalML/memory/DdrAdapter.scala) + `FenceConfig`: generic `Axi4` slave adapter with RAW/WAR fencing. Future DRAM boards should plug their own controller/PHY behind `Axi4` / `DdrAdapter` rather than generalizing `memory/ddr3/`.

---

## 2. Known Core / FPGA / ASIC Separation Gaps

1. **Gowin DSP import inside Layer 1 (`arithmetic/HardwareMul.scala`, `dsp/package.scala`)**:
   - [`HardwareMul.scala`](../spinalML/src/spinalML/arithmetic/HardwareMul.scala) directly imports `spinalML.primitives.gowin.GowinMULT18X18` (and [`dsp/package.scala`](../spinalML/src/spinalML/dsp/package.scala) aliases it).
   - `Target.ASIC` safely emits pure behavioral RTL (`useGowinDsp` returns `false`), so generated ASIC Verilog is clean, but the Scala package dependency violates strict vendor-free Layer 1 isolation.

2. **Split `Target` defaults (`Accelerator` vs `UartSoC`)**:
   - [`Accelerator.scala`](../spinalML/src/spinalML/nn/Accelerator.scala) defaults to `Target.Simulation`, whereas [`UartSoC.scala`](../spinalML/src/spinalML/io/UartSoC.scala) defaults to `Target.FPGA()` (plus `DspTarget.current` reading `SPINALML_TARGET`).
   - Compiling for `Target.ASIC` in `UartSoC` selects `SramAsicAdapter` while an unmodified `Accelerator` still elaborates with `Target.Simulation` unless both are aligned explicitly.

3. **FPGA BRAM / bitstream `init(...)` assumptions in `GemmFoldedEngine` & LUTs**:
   - [`GemmFoldedEngine.scala`](../spinalML/src/spinalML/backends/folded/GemmFoldedEngine.scala) instantiates `Mem(...)` directly for `sramA`, `sramW`, and `instrRom`, relying on FPGA bitstream initialization (`init(...)`) for `instrRom` and SFU LUTs.
   - Standard-cell ASIC flows (e.g. Sky130 / OpenRAM) cannot pre-initialize SRAM/ROMs via bitstream load and require generated SRAM macro wrappers (1RW/1R1W via `SramAsicAdapter`-style ports) or boot-time loading of `instrRom` over CSR/DMA.

4. **Host PLL hard-wired to Gowin in `UartSoC.scala`**:
   - When `pllInClkFreq != clkFreq`, [`UartSoC.scala`](../spinalML/src/spinalML/io/UartSoC.scala) directly instantiates `new GowinHostPll(...)` (`rPLL` blackbox).
   - Non-Gowin FPGA boards work out-of-the-box at crystal clock (`soc_clk_freq == clk_freq`), but need a vendor-pluggable PLL factory to run above crystal frequency.

5. **Board-specific defaults & CLI branches**:
   - [`RuntimeArtifact.scala`](../spinalML/src/spinalML/nn/RuntimeArtifact.scala) and [`FoldedParamsLoader.scala`](../spinalML/src/spinalML/nn/FoldedParamsLoader.scala) default `target: String = "tang-primer-20k-ddr3"`.
   - [`compile_flow.py`](../cli/spinalml_cli/compile_flow.py) hardcodes `top_module == "TangPrimer20kDdr3SoC"` for external DDR SoCs, and [`build_runner.py`](../cli/spinalml_cli/build_runner.py) currently parses Gowin DSP cells (`MULT18X18`, `MULT9X9`) and `gowin_pack` (no generic/ASIC synthesis target yet).
