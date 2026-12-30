# SpinalML Roadmap

This document tracks **where SpinalML stands today** and the **highest-impact priorities** for upcoming work.

---

## Current Status (Implemented & Silicon-Validated)

SpinalML has moved beyond single-layer spatial prototypes into an end-to-end ONNX/Scala-to-FPGA stack validated on real hardware:

- **Dual Execution Backends**:
  - `backends/dataflow/` — Spatial streaming pipeline (`Sequential`) for ultra-compact BRAM models.
  - `backends/folded/` — Bounded-area time-multiplexed `GemmFoldedEngine` (`PreQuant` → `GEMM` → `PostQuant` + `VectorSfuCore` + DDR3 spill).
- **ONNX Bridge (`spinalml import`)**: Automatic graph canonicalization, `QLinear*` / QDQ embedded scale extraction, static weight/bias folding, `Model.scala` codegen, and weight packing (`--pack`).
- **Physical Hardware Demos (Tang Primer 20K)**:
  - **MNIST W4A8 (`examples/Mnist/`)** — On-chip BRAM @ `40.5 MHz` / `1.5 Mbaud` UART (~151 FPS, bit-exact with NumPy).
  - **Rock-Paper-Scissors `64×64` ONNX INT8 (`examples/RockPaperScissors/`)** — External 128 MB DDR3 @ `27 MHz` / `1.5 Mbaud` UART (~13 FPS live webcam bbox + classification).
- **Multi-Level Verification**: Verilator 5 simulations with bit-exact `ModelReplica` checks, SymbiYosys formal proofs, PyTorch CPU oracles, ONNX bridge `pytest` suite, and Sentrux architectural rules.

---

## Active Priorities

### 1. Remove `GemmFolded` Memory & Area Bottlenecks
*(Context: concrete bottlenecks measured during the 64×64 vision bring-up in [`rps_64x64_limits_feedback_2026-12-23.md`](rps_64x64_limits_feedback_2026-12-23.md).)*

- [x] **Spatial `mTile` DDR3 streaming**: `BandTiling` in `FoldedPlanner.scala` (opt-in via `spatialTiling = true` in `EngineConfig`) streams horizontal row bands between `sramA` and DDR3 for `Conv2D` (including `stride > 1`), `MaxPool2D`, and `AvgPool2D`, including unaligned row widths (`rowBytes % 4 == 0`) via DMA head-skip and byte-level `WSTRB` stores with zero read-modify-write.
  - [ ] Remaining polish: enable `spatialTiling = true` by default on DDR3 presets after full-suite verification, and optionally extend streaming to `Conv1D` / `Add` / `Concat`.
- [x] **`SramArena` defragmentation / ping-pong placement**: implemented in PR #27 (`FoldedPlanner.scala`).
- [ ] **Early resource fit check**: verify estimated BSRAM/LUT usage against `boards/<slug>.json` `limits` during Scala/CLI planning *before* running a 10-minute Yosys/`nextpnr` build.
- [ ] **Leaner DDR3 weight packing**: reduce beat-alignment/tile padding overhead in `weights.bin` on 128-bit DDR targets.

### 2. Broaden ONNX & Operator Coverage (`GemmFolded` + `onnx_bridge`)
- [ ] Depthwise and grouped convolutions (`groups > 1`) to unlock MobileNet-class vision models.
- [x] Strided `Conv2D` / `Conv1D` (`stride > 1`) in `LayerSpec` / `GemmFoldedEngine` / `BandTiling` / `FoldedHandlers` / `onnx_bridge` (unblocks SqueezeNet `1.1-7` and `1.0-12-int8` checker).
- [x] Non-power-of-2 `AvgPool2D` / `AvgPool1D` window sizes and `LayerNorm1D` channel counts (uses zero-DSP shift when `isPow2`, precomputed reciprocal multiply-shift / float inverse otherwise).
- [ ] Decoder / segmentation ops: `ConvTranspose2d` and `Resize` / `Upsample`.
- [ ] Modern activations (`SiLU`, `GELU`, `HardSwish`) in `VectorSfuCore` / `PostQuant`.
- [x] Consume `QLinear*` and QDQ activation `scale` / `zero_point` directly from quantized ONNX graphs, and remove `--calib` + runtime `onnxruntime` from the CLI (`onnxruntime` kept for `tests/onnx/` only).
- [ ] Support asymmetric `UINT8` (`zp_in` / `zp_out`, `[0, 255]` clamp) in `GemmFoldedEngine` (`PreQuant` / `PostQuant`) for bit-exact silicon parity with ONNX `QLinear*` models.

### 3. Open-Source `nextpnr` Board Expansion
- [ ] Add and silicon-validate board profiles (`boards/<slug>.json` + constraints) across Gowin, AMD/Xilinx 7-Series, and Lattice ECP5/iCE40. See [`roadmap_board.md`](roadmap_board.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md).

### 4. Longer-Term Exploration (Edge Vision, SLMs & ASIC)
- [ ] Folded attention / KV-cache / RoPE / RMSNorm / INT4 weight-only blocks for edge Small Language Models.
- [ ] Higher-bandwidth host transports beyond UART (SPI, USB, Ethernet) for uncompressed real-time video streams.
- [ ] OpenLane / Sky130 standard-cell & OpenRAM (`SramAsicAdapter`) ASIC flow validation.
