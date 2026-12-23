# SpinalML CLI

The **SpinalML** command-line interface (CLI) makes it easy to orchestrate the entire FPGA design flow (SpinalHDL compilation, Verilator simulations, Yosys synthesis, NextPNR place-and-route, and openFPGALoader hardware programming) without requiring complex system-wide installations.

> [!IMPORTANT]
> **Golden rule:** Whether you run from Python sources (`python cli/main.py`) or the standalone binary (`./spinalml`), commands must **always be executed from the project root** (`spinalML/`).

---

## 1. Precompiled Standalone Binaries (Recommended)

Single-file standalone executables are automatically built and available for download on the [**GitHub Releases**](https://github.com/Juste-Leo2/spinalML/releases) page:

| Platform | Release Archive | Executable Binary |
| :--- | :--- | :--- |
| **Windows (x64)** | `spinalml-windows-x64.zip` | `spinalml-windows-x64.exe` |
| **Linux (x64)** | `spinalml-linux-x64.tar.gz` | `spinalml-linux-x64` |
| **Linux (ARM64)** | `spinalml-linux-arm64.tar.gz` | `spinalml-linux-arm64` |
| **macOS (Apple Silicon)** | `spinalml-darwin-arm64.tar.gz` | `spinalml-darwin-arm64` |
| **macOS (Intel)** | `spinalml-darwin-x64.tar.gz` | `spinalml-darwin-x64` |

### What's inside the binary?
- **Ultra-lightweight (~15 MB)**: The binary bundles the pure CLI engine (`typer`, `rich`, `requests`), FPGA board profiles (`boards/`), the hardware framework (`spinalML/`), and the build configuration (`build.mill`).
- **What is NOT bundled**: Python test environments (`pytest`, `torch`, etc.). When you run `import` or `test-all-oracle`, SpinalML automatically manages these in `~/.spinalml_tools/.venv` via `uv` (see [`docs/python-env.md`](../docs/python-env.md)).

### Quickstart with the binary:
```bash
# 1. Download and extract the executable for your OS from Releases
# 2. Navigate to the root of your SpinalML project
cd spinalML

# 3. Compile a Scala model into Verilog (first run auto-provisions Mill & OSS CAD Suite)
./spinalml compile tests/universal/UniversalOpsDemo.scala -o rtl/

# 4. Run bit-exact verification under Verilator
./spinalml test tests/universal/UniversalOpsDemo.scala
```

---

## 2. Building Binaries from Source

To build the standalone binary yourself with PyInstaller:

```bash
# From the spinalML project root:
uv pip install -r requirements.txt pyinstaller

# Run the build script
python cli/build_binary.py
```
The resulting binary will be generated in the `dist/` directory.

---

## 3. Running from Python Sources

No manual virtualenv or `pip install` is needed—`cli/main.py` auto-bootstraps `uv` and `~/.spinalml_tools/.venv` on first run:

```bash
python cli/main.py --help
```

---

## 4. Main Commands

| Command | Description |
| :--- | :--- |
| `spinalml compile <model.scala>` | Compiles a Scala model into standalone Verilog and generates the UartSoC wrapper |
| `spinalml test <model.scala>` | Runs universal bit-exact verification under Verilator C++ simulation |
| `spinalml import <model.onnx>` | Parses an ONNX model into SpinalML IR and generates `Model.scala` + weights |
| `spinalml build <model.scala>` | Yosys synthesis -> NextPNR place & route -> `.fs` bitstream generation |
| `spinalml flash` | Programs the connected USB FPGA board via openFPGALoader |
| `spinalml -a` / `--help-all` | Lists Dev verification suites (`test-all*`) and Toolchain wrappers (`setup`, `mill`, `verilator`, `yosys`, `nextpnr`, `openfpgaloader`, ...) |
