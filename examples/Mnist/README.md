# MNIST on Tang Primer 20K (On-Chip BRAM)

Handwritten digit recognition (`0–9`) running on a Sipeed Tang Primer 20K (`GW2A-18C`) without external DDR3, with a live Gradio drawing canvas comparing the FPGA output bit-for-bit against a local NumPy W4A8 reference.

![SpinalML MNIST Hardware vs Software Inference Demo](demo.gif)

## Model & Hardware Stats

- **Architecture**: `28×28` `I8` input → `Conv2D(1→2, 5×5, W4A8)` → `ReLU` → `MaxPool2D(2×2)` → `Flatten(288)` → `Linear(288→10, W4A8)` → `10` raw `I8` logits (`scale = 0.25`, host softmax)
- **Bundle**: `tang-primer-20k` (no DDR3), `1,500,000` baud, `weights.bin = 2,360 B`, `top.fs = 7,093.4 KiB`, verified `--selftest-only` bit-exact (`max|dLogit| = 0.0000`)

| Resource | Used | Capacity | Utilization |
| :--- | :---: | :---: | :---: |
| Logic Slots (LUT4+ALU+RAM16) | 6,714 | 20,736 | 32.4% |
| Registers (FF) | 3,536 | 15,552 | 22.7% |
| Block RAM (BSRAM) | 32 | 46 | 69.6% |
| DSP (MULT) | 23 | 48 | 47.9% |

| Clock Domain | Target | Max (nextpnr) | Margin |
| :--- | :---: | :---: | :---: |
| SoC (`hostPll.io_clkout`) | 40.50 MHz | 65.02 MHz | +24.52 MHz |

## Quick Start

Create a local Python 3.11 environment and install dependencies using SpinalML's managed `uv` (no activation needed). Replace `COM4` with your serial port (e.g. `COM8` on Windows, `/dev/ttyUSB0` on Linux, or `/dev/cu.usbserial-*` on macOS).

```bash
spinalml uv venv -p 3.11
```

```bash
spinalml uv pip install -r examples/Mnist/requirements.txt
```

```bash
spinalml flash examples/Mnist/top.fs --board tang-primer-20k
```

```bash
spinalml uv run examples/Mnist/inference.py --port COM4
```

Open **`http://127.0.0.1:7860`**, click **"Connect & Load Weights"**, and draw any digit (`0–9`).

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py uv venv -p 3.11
```

```bash
python cli/main.py uv pip install -r examples/Mnist/requirements.txt
```

```bash
python cli/main.py flash examples/Mnist/top.fs --board tang-primer-20k
```

```bash
python cli/main.py uv run examples/Mnist/inference.py --port COM4
```

</details>

## Self-Test (Optional)

Run a deterministic bit-exact check on digit `3` without launching Gradio:

```bash
spinalml uv run examples/Mnist/inference.py --selftest-only --port COM4
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py uv run examples/Mnist/inference.py --selftest-only --port COM4
```

</details>

## Rebuild From Scratch

```bash
spinalml build examples/Mnist/Model.scala --board tang-primer-20k
```

```bash
spinalml flash hw_build/tang-primer-20k/top.fs --board tang-primer-20k
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py build examples/Mnist/Model.scala --board tang-primer-20k
```

```bash
python cli/main.py flash hw_build/tang-primer-20k/top.fs --board tang-primer-20k
```

</details>
