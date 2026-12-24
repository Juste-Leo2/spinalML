<div align="center">

<img src="docs/assets/logo.svg" width="150" alt="SpinalML Logo" />

# SpinalML

**Experimental Machine Learning Hardware Accelerators in Scala (SpinalHDL)**

*ONNX & PyTorch-like workflows • Automated open-source FPGA flow • Bit-exact verification*

<br/>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.12](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scala: 2.12.18](https://img.shields.io/badge/Scala-2.12.18-DC322F.svg?logo=scala&logoColor=white)](https://www.scala-lang.org/)
[![SpinalHDL: 1.15.0](https://img.shields.io/badge/SpinalHDL-1.15.0-6D4C41.svg)](https://spinalhdl.github.io/SpinalDoc-RTD/)
[![Mill: 1.1.8](https://img.shields.io/badge/Mill-1.1.8-00599C.svg)](https://mill-build.org/)
[![Verilator: 5.053](https://img.shields.io/badge/Verilator-5.053-5C6BC0.svg)](https://www.veripool.org/verilator/)
[![Yosys: custom](https://img.shields.io/badge/Yosys-custom-2E7D32.svg)](https://github.com/Juste-Leo2/spinalML-toolchain)
[![nextpnr: custom](https://img.shields.io/badge/nextpnr-custom-00897B.svg)](https://github.com/Juste-Leo2/spinalML-toolchain)
[![Boards Supported: 1](https://img.shields.io/badge/Boards%20Supported-1-blue.svg)](#supported-boards--help-wanted)
[![CI - Verification](https://github.com/Juste-Leo2/spinalML/actions/workflows/ci-simulations.yml/badge.svg?branch=main)](https://github.com/Juste-Leo2/spinalML/actions/workflows/ci-simulations.yml)
[![CI - Sentrux](https://github.com/Juste-Leo2/spinalML/actions/workflows/ci-sentrux.yml/badge.svg?branch=main)](https://github.com/Juste-Leo2/spinalML/actions/workflows/ci-sentrux.yml)

</div>

---

SpinalML is an experimental hardware ML acceleration framework written in Scala using [SpinalHDL](https://spinalhdl.github.io/SpinalDoc-RTD/). It compiles ONNX models or declarative PyTorch-like Scala descriptions into synthesizable, vendor-agnostic Verilog RTL wrapped in a turnkey AXI4/UART SoC.

> [!NOTE]
> **Student Research & Experimental Project**: SpinalML is under active development. End-to-end inference is validated on physical hardware, while operator coverage, quantization flows, and board targets continue to evolve.

---

## How It Works

```mermaid
flowchart LR
    M["ONNX or Scala Model"] --> S["SpinalML\n(Verilog RTL + SoC)"]
    S --> Y["Yosys\n(Synthesis)"]
    Y --> P["nextpnr\n(Place & Route)"]
    P --> B["Bitstream\n(openFPGALoader)"]
    B --> F["FPGA Silicon"]
```

- **Vendor-Agnostic RTL**: Pure SpinalHDL datapaths separated from memory adapters (BRAM / DDR3) and board pinout profiles (`boards/`).
- **Compact & Mixed-Precision**: Spatial dataflow and time-multiplexed `GemmFolded` execution engines supporting INT4/INT8, W4A8, FP8, and BF16.
- **Automated Verification**: Every model can be simulated against bit-exact software oracles in Verilator (`spinalml test`) and checked with SymbiYosys formal proofs (`test-all-formal`).

---

## Quick Start

### Option A: Standalone CLI Binary (Recommended)

Single-file executables for **Windows**, **Linux (x64 & ARM64)**, and **macOS** are available on [**GitHub Releases**](https://github.com/Juste-Leo2/spinalML/releases) (requires ~2–3 GB free disk space; tools are auto-provisioned into `~/.spinalml_tools` on first run).

```bash
# Download a sample model (no git clone required)
curl -O https://raw.githubusercontent.com/Juste-Leo2/spinalML/main/tests/universal/Universal1DDemo.scala

# 1. Bit-exact C++ simulation under Verilator
spinalml test Universal1DDemo.scala

# 2. Or import an ONNX model into Scala + quantized weights
spinalml import model.onnx --calib calib.npy --pack --board tang-primer-20k

# 3. Synthesize, place & route, and pack bitstream (example reference board)
spinalml build Universal1DDemo.scala --board tang-primer-20k

# 4. Flash bitstream to FPGA SRAM
spinalml flash --board tang-primer-20k
```

### Option B: From Source (Development)

Requires **Python 3** — `cli/main.py` automatically bootstraps `uv`, Mill, and the open-source EDA toolchain on first run. Run `python cli/main.py -h` (or `spinalml -h`) for all commands and options.

```bash
git clone https://github.com/Juste-Leo2/spinalML.git
cd spinalML

python cli/main.py test-all -v         # ScalaTest + Verilator simulations
python cli/main.py test-all-formal -v  # SymbiYosys formal proofs
python cli/main.py test-all-oracle -v  # PyTorch CPU oracle suite
```

---

## Examples

Physical silicon demonstrations running end-to-end over UART in [`examples/`](examples/):

- [**Rock-Paper-Scissors Vision + BBox (ONNX INT8)**](examples/RockPaperScissors/README.md) - `64x64` grayscale PyTorch/ONNX INT8 CNN performing simultaneous bounding-box regression and hand gesture classification on FPGA with external DDR3 (~13 FPS live webcam demo).
- [**MNIST Mixed-Precision CNN (W4A8)**](examples/Mnist/README.md) - Compact W4A8 CNN running purely in on-chip BRAM without external DRAM (~151 FPS live Gradio drawing demo, bit-exact with NumPy).

---

## Supported Boards & Help Wanted

**I currently only own one FPGA board (Sipeed Tang Primer 20K), so help adding and validating new targets is very welcome!**

SpinalML generates vendor-agnostic RTL. Adding a new board only requires a JSON profile in `boards/<slug>.json` and a pin constraints file (no changes to the SpinalHDL core). See [**CONTRIBUTING.md**](CONTRIBUTING.md#3-how-to-add-a-new-fpga-board-target) and the [**FPGA Board Roadmap**](docs/roadmap_board.md) to port targets like **Xilinx Artix-7 / Zynq**, **Lattice ECP5 / iCE40**, **Intel**, or **other Gowin boards**.

| Vendor | Board | FPGA Device | Target Slugs | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Gowin** | **Sipeed Tang Primer 20K** | GW2A-LV18PG256C8/I7 | `tang-primer-20k` (BRAM), `tang-primer-20k-ddr3` (DDR3) | ✅ Hardware Validated |

---

## Documentation

Core guides in [`docs/`](docs/):

- [**Getting Started**](docs/getting_started.md) — Core concepts, tensors, streams, and first hardware layers.
- [**High-Level Tutorial**](docs/HighLevelTutorial.md) — PyTorch-like `Accelerator` API, quantization, and DAG topologies.
- [**Operations Reference**](docs/opsDocs.md) — Supported hardware operations and layers.
- [**Project Structure**](docs/project_structure.md) — Repository layout and 3-layer hardware architecture.
- [**UART Bridge Protocol**](docs/uart_bridge.md) — Physical UART framing and CSR map.
- [**Project Roadmap**](docs/roadmap.md) & [**Board Roadmap**](docs/roadmap_board.md) — Upcoming milestones and board targets.

---

## Contributing

Board ports, hardware operators, toolchain improvements, demos, and doc fixes are all welcome — check [**CONTRIBUTING.md**](CONTRIBUTING.md).

---

## Acknowledgements

- **[SpinalHDL](https://github.com/SpinalHDL/SpinalHDL)** for the expressive hardware description framework.
- **The [Yosys](https://github.com/YosysHQ/yosys), [nextpnr](https://github.com/YosysHQ/nextpnr), and Open-Source FPGA Community** for open synthesis, PnR, and programming tools.
- **LLM Assistance**: Large Language Models helped put this project together alongside manual architecture, hardware debugging, and physical FPGA validation.

<table>
  <tr>
    <td align="center" width="180">
      <a href="https://www.pcbway.com/">
        <img src="docs/pcbway.jpg" alt="PCBWay Logo" width="140" />
      </a>
    </td>
    <td>
      Supported by <a href="https://www.pcbway.com/">PCBWay</a> for upcoming custom FPGA hardware prototypes.
    </td>
  </tr>
</table>

---

## Citation

```bibtex
@software{adamo2026spinalml,
  author       = {Adamo, Léonard},
  title        = {{spinalML: Hardware Machine Learning Accelerators with SpinalHDL}},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/Juste-Leo2/spinalML}},
  note         = {Student project, Université de Montpellier, France}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.  
Copyright (c) 2026 Léonard Adamo.
