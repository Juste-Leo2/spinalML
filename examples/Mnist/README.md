# MNIST Hardware Accelerator on Sipeed Tang Primer 20K

This example demonstrates a complete, end-to-end Machine Learning accelerator for handwritten digit recognition (**MNIST**) synthesized and deployed on the **Sipeed Tang Primer 20K** FPGA (Gowin GW2A-18C) without external DDR3.

It features:
1. A **hardware neural network accelerator in Scala** ([`Model.scala`](Model.scala)) using the bounded-area `GemmFolded` engine (`EngineConfig.GemmFolded.tang20kCompact`).
2. A **pre-compiled no-DDR bitstream** ([`top.fs`](top.fs)) and runtime bundle ([`config.json`](config.json) + [`weights.bin`](weights.bin), 6,304 bytes) ready to flash directly to your Tang Primer 20K board.
3. A **Gradio web interface with Canvas** ([`inference.py`](inference.py)) to draw digits with a mouse or stylus in real time (plus a deterministic `--selftest-only` CLI check).
4. A **real-time UART host client** streaming drawings to on-chip FPGA BRAM and running a bit-exact side-by-side comparison against a local NumPy W4A8 RNE replica.

![SpinalML MNIST Hardware vs Software Inference Demo](example.png)

---

## 1. Network Architecture (W4A8 Mixed-Precision)

The accelerator implements a compact, hardware-optimized Convolutional Neural Network tailored for edge FPGAs:

```mermaid
flowchart LR
    A["Input<br/>28x28 (I8)"] --> B["Conv2D<br/>1->2, 5x5 (W4A8)"]
    B --> C["ReLU"]
    C --> D["MaxPool2D<br/>2x2, stride 2"]
    D --> E["Flatten<br/>(288, I8)"]
    E --> F["Linear<br/>288->10 (W4A8)"]
    F --> G["Logits Output<br/>10x I8 (scale=0.25)"]
```


> [!NOTE]
> The accelerator outputs raw **INT8 (`I8`) logits** with fixed scale `0.25` (RNE post-quantization rounding). Softmax probability normalization is computed on the host side in [`inference.py`](inference.py), which matches the FPGA hardware bit-for-bit (`max|dLogit| = 0.0000` on selftest).

- **Bounded-Area `GemmFolded` Engine**: One time-multiplexed `GemmEngine` (`macN=4, macK=4`) + `AddrGen2D` + `PostQuant` + `VectorSfuCore` executes both Conv2D and Linear passes while storing activations and weights in on-chip BRAM (`6,304` bytes packed in `weights.bin`).
- **Bit-Exact W4A8 Pipeline**: Hardware and the host NumPy replica share the exact `I8` activations, `I4` weights, and round-to-nearest-even (`RNE`) requantization shifts, giving `0.0000` logit delta across all 10 classes.

> [!TIP]
> **Model Capacity & Accuracy:** This accelerator is an ultra-compact network (only 2 convolution channels, 6,304 bytes total in `weights.bin`) designed to fit comfortably in on-chip FPGA BRAM without external DRAM. Clear, centered digits on the canvas yield the best predictions.

---

## 2. Hardware Resource Utilization (Tang Primer 20K)

Synthesized using **Yosys** (`synth_gowin -family gw2a`) and placed & routed via **nextpnr-himbaechel** (`GW2A-LV18PG256C8/I7`, `GW2A-18C`):

### Tang Primer 20K (On-Chip BRAM, `--board tang-primer-20k`)

| Resource | Used | Capacity | Utilization | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Logic (LUT4)** | **7,465** | 20,736 | **36.0 %** | OK |
| **Registers (FF)** | **3,624** | 15,552 | **23.3 %** | OK |
| **Block RAM (BSRAM)** | **32** | 46 | **69.6 %** | OK |
| **DSP (MULT)** | **22** | 48 | **45.8 %** (`22 MULT18X18`, `1 MULT9X9`) | OK |

*Measured from `python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k` (`GemmFolded` no-DDR `UartSoC`, 64-bit AXI + 4,096-word `BramAdapter`, `pnr_report.json`; plus 3,314 ALU, 93 RAM16SDP4, 622 MUX2_LUT5, 22 MUX2_LUT6, 3 MUX2_LUT7, 1 rPLL), verified `--selftest-only` + 40/40 burst bit-exact on hardware (`67.05 FPS`, `max|dLogit| = 0.0000`).*

#### Timing & Performance Summary (BRAM)
- **Target Clock**: **40.50 MHz** (from 27.00 MHz board crystal via `GowinHostPll`)
- **Estimated Fmax**: **65.24 MHz** (`hostPll.io_clkout`, Timing constraints MET, +24.74 MHz slack)
- **Bitstream Size**: **7,093.4 KiB** (`top.fs`)
- **Runtime Artifacts**: `config.json` (883 B) + `weights.bin` (6,304 B), uploaded over UART at 1,500,000 baud (`img_base_addr = 0x10000`, `weight_base_addr = 0x20000`).

### Tang Primer 20K DDR3 (Optional External 128 MB DDR3, `--board tang-primer-20k-ddr3`)

| Resource | Used | Capacity | Utilization | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Logic (LUT4)** | **12,285** | 20,736 | **59.2 %** | OK |
| **Registers (FF)** | **6,060** | 15,552 | **39.0 %** | OK |
| **Block RAM (BSRAM)** | **16** | 46 | **34.8 %** | OK |
| **DSP (MULT)** | **24** | 48 | **50.0 %** (`22 MULT18X18`, `3 MULT9X9`) | OK |

*Measured from `python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k-ddr3` (128-bit `Ddr3Lite` controller, async `hostPll.io_clkout` **72.39 MHz** vs 40.50 MHz target (+31.89 MHz slack) / `io_pclk` **102.35 MHz** vs 75.94 MHz / `io_fclk` **623.83 MHz** vs 303.77 MHz; plus 3,736 ALU, 239 RAM16SDP4, 721 MUX2_LUT5, 31 MUX2_LUT6, 12 MUX2_LUT7, 4 MUX2_LUT8, 2 rPLL, 1 DLL, 2 DQS; `7,093.4 KiB` bitstream), verified `--selftest-only --128` + 40/40 burst bit-exact on hardware (`67.23 FPS`, `max|dLogit| = 0.0000`).*

---

## 3. Installation & Python Environment Setup

> [!IMPORTANT]
> **Create a Python virtual environment for the demo/UI:** `cli/main.py` automatically bootstraps its own isolated CLI/toolchain environment, whereas [`inference.py`](inference.py) needs a user Python environment with Gradio, NumPy, PySerial, and Pillow (`examples/Mnist/requirements.txt`). Create and activate a `.venv` at the repository root before running the demo.

On Windows (PowerShell):

```powershell
# From the repository root (spinalML):
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r examples/Mnist/requirements.txt
```

On Linux / macOS:

```bash
# From the repository root (spinalML):
python3 -m venv .venv
source .venv/bin/activate
pip install -r examples/Mnist/requirements.txt
```

*(With `uv`: `uv venv` then `uv pip install -r examples/Mnist/requirements.txt` after activating `.venv`.)*

---

## 4. Flash or Build the Hardware Accelerator

From the root of the `spinalML` repository:

### Option A: Flash Pre-compiled Bitstream (Fastest)

A pre-compiled no-DDR BRAM bitstream [`examples/Mnist/top.fs`](top.fs) (40.50 MHz) is included directly in this folder. Flash it to volatile SRAM (`--sram`, default) on your Tang Primer 20K:

```bash
python cli/main.py flash examples/Mnist/top.fs --board tang-primer-20k
```

---

### Option B: Synthesize and Build from Source

If you want to re-synthesize the hardware design using Yosys and nextpnr (you can also override the SoC PLL frequency with `--clk`, e.g. `--clk 27M`):

```bash
# Classic on-chip BRAM target (40.50 MHz via GowinHostPll by default):
python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k
python cli/main.py flash hw_build/tang-primer-20k/top.fs --board tang-primer-20k

# External DDR3 target (tang-primer-20k-ddr3, 40.50 MHz host + 75.94 MHz DDR3):
python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k-ddr3
python cli/main.py flash hw_build/tang-primer-20k-ddr3/top.fs --board tang-primer-20k-ddr3 --sram
```

---

## 5. Run the Interactive Web Demo or CLI Self-Test

With your `.venv` activated from the repository root (replace `COM4` with your board serial port, e.g. `COM8` on Windows or `/dev/ttyUSB0` on Linux):

### Self-Test (Bit-Exact Hardware vs NumPy Check on Digit `3`)

```bash
# Classic BRAM bitstream (examples/Mnist/top.fs or hw_build/tang-primer-20k/top.fs):
python examples/Mnist/inference.py --selftest-only --port COM4

# External DDR3 bitstream (add --128 for 128-bit AXI4 alignment):
python examples/Mnist/inference.py --selftest-only --port COM4 --128
```

### Gradio Web Drawing Interface

```bash
# Classic BRAM bitstream:
python examples/Mnist/inference.py --port COM4

# External DDR3 bitstream:
python examples/Mnist/inference.py --port COM4 --128
```

1. Open your browser at **`http://127.0.0.1:7860`**.
2. Confirm your FPGA serial port (e.g. `COM4` on Windows or `/dev/ttyUSB0` on Linux).
3. Click **"Connect & Load Weights"** to initialize communication and upload `weights.bin` into FPGA memory.
4. Draw any digit (0-9) on the canvas: the physical Tang Primer 20K FPGA and the NumPy W4A8 reference will classify your drawing side-by-side in real time!