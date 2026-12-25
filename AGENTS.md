# AGENTS.md

Practical instructions for AI coding agents working in **SpinalML**.

---

## 1. Environment & Commands

Always run commands from the **repository root** (`spinalML/`).

- **Stack**: Scala `2.12.18` + SpinalHDL `1.15.0` via Mill `1.1.8` (`build.mill`); Python `3.12` managed automatically by `uv` at `~/.spinalml_tools/.venv`; custom OSS CAD Suite (Verilator `5.053`, Yosys, `nextpnr`, SymbiYosys, `openFPGALoader`) configured in [`cli/config.json`](cli/config.json).
- **Never `pip install` into system Python.** `cli/main.py` auto-reexecs inside `~/.spinalml_tools/.venv`. For direct Python test runs (`pytest`), invoke `~/.spinalml_tools/.venv/Scripts/python.exe` (Windows) or `~/.spinalml_tools/.venv/bin/python` (Linux/macOS).
- **Never inherit `PYTHONHOME`** into subprocesses running OSS CAD Suite scripts.

### Choosing the Right Verification Command
Run fast targeted checks first; only run heavy whole-repo suites when touching shared RTL:

- **ONNX bridge / CLI Python (`cli/`, `tests/onnx/`, `tests/cli/`)**:
  ```bash
  <managed-venv-python> -m pytest tests/onnx/ tests/cli/ -v
  ```
- **Single Scala model or test**:
  ```bash
  python cli/main.py test <path/to/ModelOrTest.scala>
  ```
- **Full verification suites** (slow — formal/tiling suites can take many minutes):
  ```bash
  python cli/main.py test-all          # ScalaTest + Verilator
  python cli/main.py test-all-oracle   # PyTorch CPU oracle comparisons
  python cli/main.py test-all-formal   # SymbiYosys formal proofs
  ```
- **Synthesis / PnR / Bitstream**:
  ```bash
  python cli/main.py build <Model.scala> --board tang-primer-20k [--synth-only | --pnr-only]
  ```
  *(Use `python cli/main.py -h` / `-a` for the full command list.)*

---

## 2. Architecture Boundaries (Hard Rules)

Respect the 3-layer separation described in [`docs/project_structure.md`](docs/project_structure.md):

1. **Layer 1 (`spinalML/src/spinalML/{nn,backends,ops,layers,activations,poolings,dtypes,attention,arithmetic,utils}`)**:
   - Pure, vendor-agnostic SpinalHDL RTL. **Zero** vendor macros (no Gowin/Xilinx/Lattice blackboxes here).
2. **Layer 2 (`spinalML/src/spinalML/memory/`)**:
   - **DO NOT modify `spinalML/src/spinalML/memory/ddr3/`** unless explicitly asked by the user — it mirrors an external DDR3 IP instantiation contract.
3. **Layer 3 (`spinalML/src/spinalML/io/`, `boards/`)**:
   - SoC wrappers (`UartSoC`, `TangPrimer20kDdr3SoC`), host PLL, UART bridge, and board JSON/constraint profiles.
4. **Sentrux Rules (`.sentrux/rules.toml`)**:
   - Keep `max_cycles = 0`, `no_god_files = true`, cyclomatic complexity `<= 30`, and **never** import `spinalML/test/**` from `spinalML/src/**`.
5. **Archive (`archive/`)**:
   - Historical reference only. Do not treat `archive/` files as active specifications or APIs, and do not modify them during normal feature/bug work.

---

## 3. Domain Rules & Common Pitfalls

- **BRAM inference**: large tensor/tile buffers MUST use `Mem` with synchronous reads (`readSync`). Using `readAsync` forces distributed LUTRAM and destroys Fmax.
- **`GemmFolded` vs `Dataflow`**:
  - `backends/folded/` (`GemmFoldedEngine`, `FoldedPlanner.scala`) time-multiplexes layers.
  - Even with DDR3 active, intermediate layer inputs/outputs currently pass through on-chip `sramA` (BSRAM) via a non-compacting first-fit `SramArena`. Watch the `46` BSRAM limit on GW2A-18C (see [`docs/rps_64x64_limits_feedback_2026-12-23.md`](docs/rps_64x64_limits_feedback_2026-12-23.md)).
- **Rounding & Numerics**:
  - Default rounding is Round-Nearest-Even (RNE; see [`docs/rounding_policy.md`](docs/rounding_policy.md)).
  - Keep Scala RTL bit-exact with `ModelReplica` / software goldens for integer/W4A8 pipelines.
- **ONNX Bridge (`cli/spinalml_cli/onnx_bridge/`)**:
  - Static QDQ weight/bias `DequantizeLinear` nodes are constant-folded in `canonicalize.py`; quantized per-channel ORT QDQ models require opset `>= 13`.
  - Keep real regression coverage in [`tests/onnx/test_onnx_bridge.py`](tests/onnx/test_onnx_bridge.py) (fixture `tests/onnx/fixtures/mnist-12.onnx`) passing.
- **Board Profiles (`boards/*.json`)**:
  - `tang-primer-20k.json` targets `40.5 MHz` (`GowinHostPll`) and `1.5 Mbaud` UART; `tang-primer-20k-ddr3.json` targets `27 MHz` host + `75.94 MHz` DDR3 `pclk` with `--placer-heap-timingweight 4 --placer-heap-critexp 1 --router router2 --seed 1`.
  - Do not change board clocks, baud rates, or `nextpnr` placer/router tuning without full P&R timing verification and hardware re-validation.
- **Bitstreams & Weights**:
  - `.gitignore` keeps `!examples/**/weights.bin` tracked.
  - Never overwrite checked-in `examples/*/top.fs` with untested builds; when hardware-flashing Tang Primer 20K SRAM during validation, flash twice to eliminate stale SRAM configuration issues.

---

## 4. Truthfulness & Change Hygiene

- Keep edits minimal, modular, and scoped to the task.
- Never report tests, P&R utilization, Fmax, or hardware runs as passing unless you ran them after your final edit and observed the exact numbers in tool output (`pnr_report.json`, pytest/Mill logs, serial output).
- Do not fabricate metrics, skip failing assertions, or modify `.sentrux/` rules to bypass checks.
