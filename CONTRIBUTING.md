# Contributing to SpinalML

Thanks for wanting to contribute! SpinalML is an experimental project under active development, so these guidelines stay simple and practical.

---

## 1. Before You Start (Avoid Duplicate Work)

The most useful contributions fix a **real bug** or address a **concrete gap** (see [`docs/roadmap.md`](docs/roadmap.md) and [`docs/roadmap_board.md`](docs/roadmap_board.md)). Right now development focus is on the **`GemmFolded` engine** (`backends/folded/`) rather than the spatial dataflow engine (`backends/dataflow/`), due to FPGA resource limits.

- **Open an issue first** for anything beyond a tiny targeted fix (typos, docs tweaks, or ~5-10 lines): check existing issues and open a short one explaining what you plan to work on, so we don't accidentally implement the same thing twice.
- **Keep the issue simple and human**: write it in your own words to explain the goal clearly. AI translation or light rephrasing is fine, as long as Markdown formatting stays minimal.
- **No need to wait indefinitely**: opening an issue is mainly for visibility, not a strict gate - you can start experimenting right away, keeping in mind that unaligned changes may need adjustments or could be declined.
- Keep PRs small and focused on one topic.

---

## 2. Where Help Is Most Welcome

- **New `nextpnr`-compatible FPGA boards** ([`docs/roadmap_board.md`](docs/roadmap_board.md)): add `boards/<slug>.json` (modeled on [`boards/tang-primer-20k.json`](boards/tang-primer-20k.json)) and `boards/constraints/<slug>.<cst|xdc|lpf>`, test with `build` and `flash`, and attach your utilization/Fmax and hardware test output.
- **`GemmFolded` & memory limits** ([`docs/rps_64x64_limits_feedback_2026-12-23.md`](docs/rps_64x64_limits_feedback_2026-12-23.md)): `mTile` DDR3 streaming, `SramArena` defragmentation, early BSRAM capacity checks.
- **ONNX bridge & operators**: new canonicalization rules/tests in `cli/spinalml_cli/onnx_bridge/` and `tests/onnx/`, or missing ops (`groups > 1`, `Resize`, `ConvTranspose2d`, `SiLU`/`GELU`).
- **Examples, tests, and documentation**.

---

## 3. A Few Boundaries

- **Keep the 3-layer separation** ([`docs/project_structure.md`](docs/project_structure.md)): keep `nn/`, `backends/`, `ops/`, and `layers/` vendor-agnostic (no FPGA-specific macros).
- **Don't modify `spinalML/src/spinalML/memory/ddr3/`** without discussing it first (it mirrors an external Tang Primer 20K DDR3 IP).
- **Memory & numerics**: use `Mem` with `readSync` for large RTL buffers (so FPGA tools infer BRAM), follow RNE rounding ([`docs/rounding_policy.md`](docs/rounding_policy.md)), and preserve bit-exact `ModelReplica` parity.
- **Clean code**: keep changes modular with low complexity, no cyclic dependencies, and no imports from `spinalML/test/**` inside `spinalML/src/**`.

---

## 4. Verification

No manual toolchain setup is needed - run from the repo root with Python 3 (`python cli/main.py -h`). Run the checks that match your changes:

- **Python CLI / `onnx_bridge`**: `pytest tests/onnx/ tests/cli/ -v` (using `~/.spinalml_tools/.venv`).
- **Scala RTL**: `python cli/main.py test <Target.scala>` (or `test-all`, `test-all-formal`, `test-all-oracle` filtered with `-k`).
- **Board / hardware**: attach `build` utilization/Fmax output and hardware run logs.

---

## 5. Ownership & AI Assistants

Using AI coding tools is totally fine - point them to [`AGENTS.md`](AGENTS.md) first.

That said, **you remain responsible for the code you submit**: keep it readable and maintainable, review the diff, run the relevant tests locally, and write the PR description yourself in your own words.
