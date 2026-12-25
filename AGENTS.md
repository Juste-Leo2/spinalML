# AGENTS.md

Instructions for AI coding agents working on **SpinalML**.

> This project is under active development: some existing areas do not yet strictly follow every rule below. Do not trigger unrequested global refactors outside your task scope.

## Behavior

- You may run `git commit` and `git push`.
- **Never generate Pull Request descriptions from scratch.**
  - You may suggest a fitting PR title and explain the changes made to the user (this restriction applies only to the description).
  - The user writes the PR description in their native language; your role is only to translate and lightly rephrase it for clarity, keeping Markdown formatting minimal.
- If a change is large or spans multiple areas of the codebase, recommend splitting it into smaller commits/PRs. The user has the final say.
- Run regression tests covering the modified files (Scala, formal, and/or Python as appropriate).
- Never report tests, builds, or hardware metrics as passing unless you actually ran them after your last edit and observed the output.

## Coding Conventions

- Prefer reusable functions and classes over duplicated logic.
- Keep comments minimal and avoid numbered step comments. Only comment on what the code itself does not show: overall intent, non-obvious links to other modules, or non-trivial data handling.
- Keep code modular with low complexity, no cyclic dependencies, and no imports from `spinalML/test/**` inside `spinalML/src/**`. Running Sentrux is optional as long as these principles are respected.
- For large RTL buffers, use `Mem` with synchronous reads (`readSync`, never `readAsync`) so FPGA tools infer BRAM instead of LUTRAM.

## Environment & Commands

Always run commands from the repository root (`spinalML/`).

- Prefer the CLI (`python cli/main.py`): Python 3 alone is enough; it automatically provisions the toolchain and manages `~/.spinalml_tools/.venv`.
- You may install extra packages into `~/.spinalml_tools/.venv` using the `uv` binary inside `~/.spinalml_tools`. Do **not** modify the system Python or OSS CAD Suite's Python environment (unless strictly required by that environment).

Common commands:

```bash
python cli/main.py -a                               # full command list
python cli/main.py test <path/ModelOrTest.scala>    # targeted Verilator simulation
python cli/main.py test-all -k "test-name"          # filtered ScalaTest suite
python cli/main.py test-all-formal -k "test-name"   # SymbiYosys formal proofs
python cli/main.py test-all-oracle -k "test-name"   # PyTorch CPU oracle comparison
```

For Python tests (`cli/`, `tests/onnx/`, `tests/cli/`), run `pytest` via `~/.spinalml_tools/.venv/Scripts/python.exe` (Windows) or `~/.spinalml_tools/.venv/bin/python` (Linux/macOS).

## Project Layout

- **Generic core (portable across FPGAs/ASICs)**:
  `spinalML/src/spinalML/{nn, backends, ops, layers, activations, poolings, dtypes, attention, arithmetic, utils}/`
  Corresponding tests live in `spinalML/test/` and formal specs in `spinalML/test/symbolicTest/`.
- **Memory**:
  `spinalML/src/spinalML/memory/` holds generic memory blocks and adapters (`BramAdapter`, `DdrAdapter`, `DMAReader`, etc.).
  Exception: `spinalML/src/spinalML/memory/ddr3/` is the Tang Primer 20K (Gowin GW2A) DDR3 controller/PHY — do not modify it unless explicitly asked.
- **SoC integration & vendor primitives**:
  `spinalML/src/spinalML/io/` (`UartSoC`, `TangPrimer20kDdr3SoC`, UART bridge, host PLL) and `spinalML/src/spinalML/primitives/`.
- **Board profiles & constraints**:
  `boards/` holds one JSON profile per configuration (typically one without DRAM and one with DRAM), preconfigured for AI inference. Do not alter clocks, baud rates, or `nextpnr` flags without P&R and hardware re-validation.
  `boards/constraints/` holds physical pin/timing constraints (format depends on the FPGA: `.cst`, `.sdc`, `.xdc`, `.lpf`, etc.).
- **Other directories**:
  - `tests/`: `cli/`, `onnx/`, `oracle/`, and `universal/` tests (used by `python cli/main.py test <file.scala>`).
  - `cli/`: Python CLI implementation (`onnx_bridge`, build/flash/test runners).
  - `examples/`: validated end-to-end demos (do not overwrite `examples/*/top.fs` with untested builds).
  - `archive/`: historical development files — do not treat them as active specs or modify them.
