# Project Structure & Architecture

This document maps the **SpinalML** repository: architectural partitioning, directory layout, and verification layers.

SpinalML is an open-source hardware Machine Learning acceleration library written in Scala using [SpinalHDL](https://spinalhdl.github.io/SpinalDoc-RTD/).

---

## 1. Dual-Target Architecture: The 3-Layer Sandwich

To support both FPGA deployment and standard-cell ASIC exploration, SpinalML separates hardware responsibilities into three layers:

```text
+-------------------------------------------------------------------------+
| LAYER 1: ALGORITHMIC CORE & EXECUTION BACKENDS (Portable RTL)           |
| - High-level API (`nn/`: `Accelerator`, `LayerSpec`, `DagGraph`,        |
|   `MemorySpec`, `RuntimeArtifact`)                                      |
| - Two decoupled execution backends selectable via `EngineConfig`:       |
|   * `backends/folded/`   : Bounded-area time-multiplexed GEMM +         |
|     Vector/SFU + PostQuant + DDR3 spill engine (`GemmFoldedEngine`)     |
|   * `backends/dataflow/` : Spatial per-layer streaming (`Sequential`)   |
| - Shared primitives (`dtypes/`, `ops/`, `dsp/`, `activations/`,         |
|   `poolings/`, `layers/`, `attention/`, `arithmetic/`, `utils/`)        |
+-------------------------------------------------------------------------+
| LAYER 2: MEMORY ADAPTERS (`memory/`)                                    |
| - Generic interface (`MemoryAdapter`, `BramAdapter`, `DdrAdapter`,      |
|   `SramAsicAdapter`, `DMAReader`, `DMAReader2D`, `DMAWriter`)           |
| - Board-specific DRAM controller/PHY kept isolated (`memory/ddr3/`)     |
+-------------------------------------------------------------------------+
| LAYER 3: BOARD & SOC INTEGRATION (`io/`, `boards/`)                     |
| - SoC tops (`UartSoC`, `TangPrimer20kDdr3SoC`), UART bridge, host PLL   |
| - Board JSON profiles and physical pin/timing constraints               |
+-------------------------------------------------------------------------+
```

*(Note: known separation gaps during active development are tracked in [`architecture_separation_gaps.md`](architecture_separation_gaps.md).)*

---

## 2. Repository Directory Layout

```text
spinalML/
├── build.mill                          # Mill build config (Scala 2.12.18, SpinalHDL 1.15.0)
├── README.md                           # Overview, quick start, examples, and doc index
├── CONTRIBUTING.md                     # Contribution workflow and boundaries
├── AGENTS.md                           # Instructions for AI coding agents
├── LICENSE                             # MIT License
├── CITATION.cff                        # Citation metadata
├── requirements.txt                    # Minimal CLI runtime (pins live in cli/config.json)
│
├── boards/                             # Hardware target profiles
│   ├── tang-primer-20k.json            # On-chip BRAM profile (40.5 MHz, 1.5 Mbaud UART)
│   ├── tang-primer-20k-ddr3.json       # External DDR3 profile (27 MHz, 1.5 Mbaud UART)
│   └── constraints/                    # Physical pin & timing constraints (.cst, .sdc, ...)
│       ├── tang-primer-20k.cst
│       ├── tang-primer-20k-ddr3.cst
│       └── tang-primer-20k-ddr3.sdc
│
├── cli/                                # Python CLI & ONNX bridge
│   ├── main.py                         # Entry point (`python cli/main.py`)
│   ├── config.json                     # Pinned toolchain URLs and Python package groups
│   └── spinalml_cli/
│       ├── onnx_bridge/                # ONNX import, canonicalization, PTQ, codegen
│       ├── board.py                    # Board JSON loader
│       ├── compile_flow.py             # AutoRunner elaboration and SoC selection
│       ├── build_runner.py             # Yosys -> nextpnr -> bitstream pipeline
│       ├── flash_runner.py             # openFPGALoader integration
│       ├── test_runner.py              # Mill / Verilator test runner
│       ├── formal_runner.py            # SymbiYosys formal runner
│       ├── installer.py                # Automatic toolchain provisioning
│       ├── pyenv.py                    # Managed uv virtualenv (~/.spinalml_tools/.venv)
│       └── uart_host.py                # Host UART client
│
├── docs/                               # Active documentation
│   ├── getting_started.md              # Starter template, CLI commands, and DagGraph snippet
│   ├── opsDocs.md                      # Operations, layers, activations, and poolings reference
│   ├── project_structure.md            # Repository layout and 3-layer architecture (this file)
│   ├── roadmap.md                      # Current status and active priorities
│   ├── roadmap_board.md                # nextpnr-compatible FPGA board matrix
│   ├── uart_bridge.md                  # UART CSR protocol and packet framing
│   ├── rounding_policy.md              # Default RNE rounding policy
│   ├── symbolicTest.md                 # Formal verification overview
│   ├── universalTestEngine.md          # `spinalml test` harness overview
│   ├── gemm_folded_architecture_2026-12-16.md
│   ├── onnx_canonicalization_contract_2026-12-19.md
│   ├── rps_64x64_limits_feedback_2026-12-23.md
│   ├── architecture_separation_gaps.md
│   └── radxa-runner-setup.md
│
├── examples/                           # End-to-end hardware demos
│   ├── Mnist/                          # W4A8 CNN on on-chip BRAM + Gradio UI
│   └── RockPaperScissors/              # 64x64 ONNX INT8 CNN + BBox on DDR3 + live webcam
│
├── scripts/                            # Host utilities
│   └── test_hardware_1d.py
│
├── spinalML/
│   ├── src/spinalML/                   # Hardware RTL source code
│   │   ├── dtypes/, arithmetic/, dsp/  # Numerical types and multiplier mapping
│   │   ├── tensors/, interfaces/       # Tensor[T] and AXI4 / AXI-Lite / stream helpers
│   │   ├── ops/, activations/, poolings/, layers/, attention/, utils/
│   │   ├── nn/                         # `Accelerator`, `LayerSpec`, `DagGraph`, `RuntimeArtifact`
│   │   ├── backends/
│   │   │   ├── folded/                 # `GemmFoldedEngine`, `FoldedPlanner`, `VectorSfuCore`, ...
│   │   │   └── dataflow/               # Spatial `Sequential` backend
│   │   ├── memory/                     # Generic adapters/DMAs + isolated `memory/ddr3/`
│   │   ├── io/                         # `UartSoC`, `TangPrimer20kDdr3SoC`, `GowinHostPll`, UART
│   │   ├── primitives/                 # Vendor blackbox wrappers (e.g. `gowin/`)
│   │   └── examples/                   # Standalone Scala RTL templates
│   │
│   └── test/src/spinalML/              # ScalaTest / Verilator & formal verification
│       ├── ops/, layers/, engine/, ... # Unit and backend tests mirroring src/
│       ├── harness/, replica/          # Universal SoC sim harness and bit-exact oracles
│       └── symbolicTest/               # SymbiYosys formal specs
│
├── tests/
│   ├── cli/                            # Python CLI & UART host pytest suite
│   ├── onnx/                           # ONNX bridge pytest suite + `fixtures/mnist-12.onnx`
│   ├── oracle/                         # PyTorch CPU oracle comparison suite
│   └── universal/                      # Standalone Scala demos for `spinalml test`
│
└── archive/                            # Historical code and archived docs (not active)
```

---

## 3. Multi-Level Verification Strategy

1. **Formal Verification (SymbiYosys)**: proves stream handshakes, backpressure, and absence of deadlocks (`python cli/main.py test-all-formal`).
2. **Cycle-Accurate Simulation (Verilator 5)**: compiles generated Verilog RTL with AXI4 memory models (`python cli/main.py test-all`).
3. **Bit-Exact Oracles & Universal Test Engine**: verifies hardware outputs against `ModelReplica` (`python cli/main.py test <Model.scala>`) and PyTorch CPU (`python cli/main.py test-all-oracle`).
4. **Python Tooling Tests**: validates `onnx_bridge` (including ORT parity) and UART host encoding via `pytest` on `tests/onnx/` and `tests/cli/`.
