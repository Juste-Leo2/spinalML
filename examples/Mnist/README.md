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
| **Logic (LUT4)** | **8,710** | 20,736 | **42.0 %** | OK |
| **Registers (FF)** | **3,102** | 15,552 | **19.9 %** | OK |
| **Block RAM (BSRAM)** | **32** | 46 | **69.6 %** | OK |
| **DSP (MULT)** | **16** | 48 | **33.3 %** (`MULT18X18`) | OK |

*Measured from the 2026-12-18 `GemmFolded` no-DDR `UartSoC` build (64-bit AXI + 4,096-word `BramAdapter`, `pnr_report.json`; plus 2,454 ALU, 93 RAM16SDP4, 689 MUX2_LUT5, 92 MUX2_LUT6, 29 MUX2_LUT7, 6 MUX2_LUT8), verified bit-exact on `COM8` (`max|dLogit| = 0.0000`).*

#### Timing & Performance Summary (BRAM)
- **Target Clock**: 27.00 MHz
- **Estimated Fmax**: **39.03 MHz** (Timing constraints MET, +12.03 MHz slack)
- **Bitstream Size**: **7,093.4 KiB** (`top.fs`)
- **Runtime Artifacts**: `config.json` (840 B) + `weights.bin` (6,304 B), uploaded over UART at 115,200 baud (`img_base_addr = 0x10000`, `weight_base_addr = 0x20000`).

### Tang Primer 20K DDR3 (Optional External 128 MB DDR3, `--board tang-primer-20k-ddr3`)

| Resource | Used | Capacity | Utilization | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Logic (LUT4)** | **12,985** | 20,736 | **62.6 %** | OK |
| **Registers (FF)** | **5,912** | 15,552 | **38.0 %** | OK |
| **Block RAM (BSRAM)** | **16** | 46 | **34.8 %** | OK |
| **DSP (MULT)** | **16** | 48 | **33.3 %** (`MULT18X18`) | OK |

*Measured from `cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k-ddr3` (128-bit `ddr3-lite` controller, estimated `89.86 MHz` on `27.00 MHz` constraint, `7,093.4 KiB` bitstream), verified bit-exact on `COM8` (`max|dLogit| = 0.0000` with 128-bit aligned `weights.bin`).*

---

## 3. Installation & Environment Setup

> [!IMPORTANT]
> **Work from the repository root:** Ensure your Python virtual environment (`.venv`) is activated at the root of the `spinalML` project before running commands.

Install the required dependencies directly using `uv` (or standard `pip`):

```bash
# From the repository root (spinalML):
uv pip install -r examples/Mnist/requirements.txt
```

*(Alternatively: `pip install -r examples/Mnist/requirements.txt`)*

---

## 4. Flash or Build the Hardware Accelerator

From the root of the `spinalML` repository:

### Option A: Flash Pre-compiled Bitstream (Fastest)

A pre-compiled bitstream [`examples/Mnist/top.fs`](top.fs) is included directly in this folder. You can flash it immediately to your Tang Primer 20K:

```bash
python cli/main.py flash examples/Mnist/top.fs --board tang-primer-20k
```

---

### Option B: Synthesize and Build from Source

If you want to re-synthesize the hardware design using Yosys and nextpnr:

```bash
# Classic on-chip BRAM target:
python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k
python cli/main.py flash hw_build/tang-primer-20k/top.fs --board tang-primer-20k

# External DDR3 target (tang-primer-20k-ddr3):
python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k-ddr3
python cli/main.py flash --board tang-primer-20k-ddr3 --sram
```

---

## 5. Run the Interactive Web Demo or CLI Self-Test

Verify hardware bit-exactness on the pre-loaded selftest digit (`3`) from the repository root:

```bash
python examples/Mnist/inference.py --selftest-only --port COM8
```

Or launch the Gradio drawing application:

```bash
python examples/Mnist/inference.py
```

1. Open your browser at **`http://127.0.0.1:7860`**.
2. Select your FPGA serial port (e.g. `COM8` on Windows or `/dev/ttyUSB0` on Linux).
3. Click **"Connect & Load Weights"** to initialize communication and upload `weights.bin` into BRAM.
4. Draw any digit (0-9) on the canvas: the physical Tang Primer 20K FPGA and the NumPy W4A8 reference will classify your drawing side-by-side in real time!