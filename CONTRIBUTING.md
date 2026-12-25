# Contributing to SpinalML

Thanks for wanting to help improve **SpinalML**!

The codebase spans Scala/SpinalHDL RTL, Python CLI/ONNX tooling, and open-source FPGA flows. These guidelines are meant to keep contributions **easy to start, focused, and safe** without getting in your way.

> [!NOTE]
> If you are using an AI coding assistant, please also have it read [`AGENTS.md`](AGENTS.md) before editing code.

---

## 1. How to Contribute Effectively

- **Small, focused PRs work best**: one board profile, one bug fix, one ONNX rule, or one test/doc cleanup per PR makes review fast.
- **Open an issue first for large core RTL changes**: if you plan to modify `GemmFoldedEngine`, `FoldedPlanner`, `Accelerator`, or `UartSoC` interfaces, start a short discussion first so design choices stay aligned.
- **Small fixes, board PRs, ONNX canonicalization rules, tests, and docs** can go straight to a PR.

---

## 2. Where Help Has the Biggest Impact

### A. Porting & Validating `nextpnr`-Compatible FPGA Boards (High Priority)
Physical testing today is limited to a single board (**Sipeed Tang Primer 20K**). If you own another board in [`docs/roadmap_board.md`](docs/roadmap_board.md), your help is hugely valuable!

1. Create `boards/<board-slug>.json` using [`boards/tang-primer-20k.json`](boards/tang-primer-20k.json) as a reference (clock, baud rate, memory/DDR block, Yosys/`nextpnr` flags, `openFPGALoader` target, resource `limits`).
2. Add pin constraints under `boards/constraints/<board-slug>.<cst|xdc|lpf>` (`clk`, `reset_n`, `uart_rx`, `uart_tx`, optional LEDs).
3. Test build & flash:
   ```bash
   python cli/main.py build tests/universal/Universal1DDemo.scala --board <board-slug>
   python cli/main.py flash hw_build/<board-slug>/top.fs --board <board-slug>
   ```
4. Attach your resource/Fmax report (`pnr_report.json` or build output) and hardware test log in the PR.

### B. Solving `GemmFolded` & Planner Bottlenecks
Real deployment limits are documented in [`docs/rps_64x64_limits_feedback_2026-12-23.md`](docs/rps_64x64_limits_feedback_2026-12-23.md) and [`docs/roadmap.md`](docs/roadmap.md):
- Spatial `mTile` DDR3 streaming to bound on-chip `sramA` BSRAM usage.
- `SramArena` defragmentation / ping-pong placement in [`FoldedPlanner.scala`](spinalML/src/spinalML/backends/folded/FoldedPlanner.scala).
- Early BSRAM/LUT capacity checks in CLI/Scala before running Yosys/`nextpnr`.

### C. Extending `onnx_bridge` & Folded Operators
- Adding canonicalization passes in `cli/spinalml_cli/onnx_bridge/canonicalize.py` + ORT parity tests in `tests/onnx/`.
- Supporting depthwise/grouped `Conv2D`, `Resize`/`Upsample`, `ConvTranspose2d`, or `SiLU`/`GELU` in `GemmFolded`.

### D. Demos, Tests & Documentation
- End-to-end quantized demos in [`examples/`](examples/) and clear doc improvements.

---

## 3. Architecture & Rules Not to Break

1. **Keep the 3-Layer Boundary Clean** ([`docs/project_structure.md`](docs/project_structure.md)):
   - **Layer 1 (`nn/`, `backends/`, `ops/`, `layers/`, `activations/`, `poolings/`, `dtypes/`, `attention/`)**: pure portable SpinalHDL RTL — **no vendor-specific primitives**.
   - **Layer 2 (`memory/`)**: memory adapters. **Do not modify `spinalML/src/spinalML/memory/ddr3/`** unless explicitly coordinated (its instantiation contract mirrors an external DDR3 IP).
   - **Layer 3 (`io/`, `boards/`)**: board-specific SoCs, PLLs, UART bridge, and constraints.
2. **Synchronous Memory for FPGA BRAM**: large buffers must use `Mem` with `readSync` (avoid `readAsync`, which infers LUTRAM and kills Fmax).
3. **Numerical & Bit-Exact Contracts**: default rounding is Round-Nearest-Even (RNE, [`docs/rounding_policy.md`](docs/rounding_policy.md)); hardware must stay bit-exact with `ModelReplica` / software goldens.
4. **Structural Hygiene (`.sentrux/rules.toml`)**: `0` cyclic dependencies, cyclomatic complexity `<= 30`, no god files, and never import `spinalML/test/**` from `spinalML/src/**`.

---

## 4. Setup & Verification Checklist

No manual Python or EDA toolchain setup is required — run from the repository root with **Python 3** (`cli/main.py` bootstraps `uv`, `~/.spinalml_tools/.venv`, Mill, Verilator, Yosys, and `nextpnr` automatically; run `python cli/main.py -h` for all commands).

Run the checks that match what you changed:

- **Python CLI / `onnx_bridge` changes**:
  ```bash
  # Using the CLI-managed venv (~/.spinalml_tools/.venv)
  pytest tests/onnx/ tests/cli/ -v
  ```
- **Scala RTL changes**:
  ```bash
  python cli/main.py test <RelevantTestOrModel.scala>
  # Full suites when touching shared core / ops:
  python cli/main.py test-all
  python cli/main.py test-all-oracle
  python cli/main.py test-all-formal
  ```
- **Board / Hardware changes**: attach `build` utilization + Fmax output and physical test logs.

---

## 5. Using AI Coding Assistants

AI tools (Claude, Gemini, GPT, DeepSeek, Copilot, etc.) are welcome. Just keep PRs understandable and verified:
- Point your assistant to [`AGENTS.md`](AGENTS.md).
- Write the PR description yourself in plain words explaining *what* changed and *why*.
- Only open a PR after running the relevant tests locally and verifying the generated diff.
