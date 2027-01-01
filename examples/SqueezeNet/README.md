# SqueezeNet 1.0 INT8 on Tang Primer 20K (DDR3)

ImageNet-1k image classification (`1,000` classes) running on a Sipeed Tang Primer 20K (`GW2A-18C`, `128 MB` DDR3) with instructions and weights streamed from DDR3.

Model source: [`onnxmodelzoo/squeezenet1.0-12-int8`](https://huggingface.co/onnxmodelzoo/squeezenet1.0-12-int8) on Hugging Face ([direct ONNX download](https://huggingface.co/onnxmodelzoo/squeezenet1.0-12-int8/resolve/main/squeezenet1.0-12-int8.onnx)).

![Tang Primer 20K SqueezeNet 1.0 INT8 Demo](demo.gif)

## Model & Hardware Stats

- **Input**: `224×224×3` HWC `I8` (`150,528 B`, `input_scale = 1.077416`, `@ 0x00010000`)
- **Output**: `1,000` `I8` logits (`output_scale = 1.847718`) — bundle keeps hardware `SOFTMAX`; `inference.py` reads pre-softmax `pool10_1` (`0x0442AE70`) and applies float32 `softmax` for calibrated Top-5 probabilities (pass `--raw-logits-addr none` to use hardware `SOFTMAX` bytes directly)
- **Bundle**: `tang-primer-20k-ddr3`, `1,500,000` baud, `model.bin = 1,461,376 B` (`@ 0x00040000`, `69,888 B` instructions @ offset `1,391,488`), DDR3 spill = `4,371,040 B` (`@ 0x04000000`)
- **Latency (`27 MHz`)**: `~940 ms` UART upload + `~1,650 ms` compute/read (**`~2.59 s` total**)

| Resource | Used | Capacity | Utilization |
| :--- | :---: | :---: | :---: |
| Logic Slots (LUT4+ALU+RAM16) | 14,263 | 20,736 | 68.8% |
| Registers (FF) | 6,967 | 15,552 | 44.8% |
| Block RAM (BSRAM) | 37 | 46 | 80.4% |
| DSP (MULT) | 24 | 48 | 50.0% |

| Clock Domain | Target | Max (nextpnr) | Margin |
| :--- | :---: | :---: | :---: |
| SoC (`io_sys_clk`) | 27.00 MHz | 44.14 MHz | +17.14 MHz |
| DDR3 Bridge (`io_pclk`) | 75.94 MHz | 92.33 MHz | +16.39 MHz |
| DDR3 PHY (`io_fclk`) | 303.77 MHz | 482.63 MHz | +178.86 MHz |

## Quick Start

Create a local Python 3.11 environment and install dependencies using SpinalML's managed `uv` (no activation needed). Replace `COM4` with your serial port (e.g. `COM8` on Windows, `/dev/ttyUSB0` on Linux, or `/dev/cu.usbserial-*` on macOS).

```bash
spinalml uv venv -p 3.11
```

```bash
spinalml uv pip install -r examples/SqueezeNet/requirements.txt
```

```bash
spinalml flash examples/SqueezeNet/top.fs --board tang-primer-20k-ddr3
```

```bash
spinalml uv run examples/SqueezeNet/inference.py --fpga COM4
```

Omit `--fpga COM4` to run the ONNX Runtime CPU reference only. For a single headless image test:

```bash
spinalml uv run examples/SqueezeNet/inference.py --fpga COM4 --image path/to/photo.jpg
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py uv venv -p 3.11
```

```bash
python cli/main.py uv pip install -r examples/SqueezeNet/requirements.txt
```

```bash
python cli/main.py flash examples/SqueezeNet/top.fs --board tang-primer-20k-ddr3
```

```bash
python cli/main.py uv run examples/SqueezeNet/inference.py --fpga COM4
```

```bash
python cli/main.py uv run examples/SqueezeNet/inference.py --fpga COM4 --image path/to/photo.jpg
```

</details>

## Rebuild From Scratch

Download `squeezenet1.0-12-int8.onnx` from [Hugging Face](https://huggingface.co/onnxmodelzoo/squeezenet1.0-12-int8/resolve/main/squeezenet1.0-12-int8.onnx) (or reuse the cached copy under `tests/onnx/.cache/`), then:

```bash
spinalml import tests/onnx/.cache/squeezenet1.0-12-int8.onnx -o out/squeezenet --pack --package examples.SqueezeNet --board tang-primer-20k-ddr3
```

```bash
spinalml build out/squeezenet/Model.scala --board tang-primer-20k-ddr3 -o out/squeezenet/hw
```

```bash
spinalml flash out/squeezenet/hw/top.fs --board tang-primer-20k-ddr3
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py import tests/onnx/.cache/squeezenet1.0-12-int8.onnx -o out/squeezenet --pack --package examples.SqueezeNet --board tang-primer-20k-ddr3
```

```bash
python cli/main.py build out/squeezenet/Model.scala --board tang-primer-20k-ddr3 -o out/squeezenet/hw
```

```bash
python cli/main.py flash out/squeezenet/hw/top.fs --board tang-primer-20k-ddr3
```

</details>
