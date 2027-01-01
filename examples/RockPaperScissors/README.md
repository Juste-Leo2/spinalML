# Rock-Paper-Scissors on Tang Primer 20K (DDR3)

Real-time hand gesture recognition (`empty`, `rock`, `paper`, `scissors`) and bounding-box detection running on a Sipeed Tang Primer 20K (GW2A-18C, 128 MB DDR3).

![Tang Primer 20K Rock-Paper-Scissors Demo](demo.gif)

## Model & Hardware Stats

Input: 64x64 grayscale I8 (4,096 B, `in_scale = 0.006696`) -> 6 Conv2d (4, 12, 16, 48, 64, 64) + MaxPool2d + Linear (1024 -> 128 -> 8) -> 8 I8 outputs (4 classes, 4 box * 10, `out_scale = 0.086873`).  
Bundle: tang-primer-20k-ddr3, 1,500,000 baud, weights.bin = 232,064 B, DDR3 spill = 102,400 B (`@ 0x04000000`), hardware test: 10/10 vs ORT (`7/10` exact, max `1 LSB`), `78.1 ms` RTT (prior PR #31 full sweep: `732/732`, `94.48%` exact).

| Resource | Used | Capacity | Utilization |
| :--- | :---: | :---: | :---: |
| Logic Slots (LUT4+ALU+RAM16) | 11,676 | 20,736 | 56.3% |
| Registers (FF) | 6,371 | 15,552 | 41.0% |
| Block RAM (BSRAM) | 30 | 46 | 65.2% |
| DSP (MULT) | 22 | 48 | 45.8% |

| Clock Domain | Target | Max (nextpnr) | Margin |
| :--- | :---: | :---: | :---: |
| SoC (io_sys_clk) | 27.00 MHz | 68.30 MHz | +41.30 MHz |
| DDR3 Bridge (io_pclk) | 75.94 MHz | 104.37 MHz | +28.43 MHz |
| DDR3 PHY (io_fclk) | 303.77 MHz | 623.83 MHz | +320.06 MHz |

## Quick Start

Create a local Python 3.11 environment, install dependencies, flash the pre-compiled bitstream, and run the live camera demo using SpinalML's managed `uv` (no activation needed). Replace `COM4` with your serial port (e.g. `COM8` on Windows, `/dev/ttyUSB0` on Linux, or `/dev/cu.usbserial-*` on macOS).

```bash
spinalml uv venv -p 3.11
```

```bash
spinalml uv pip install -r examples/RockPaperScissors/requirements.txt
```

```bash
spinalml flash examples/RockPaperScissors/top.fs --board tang-primer-20k-ddr3
```

```bash
spinalml uv run examples/RockPaperScissors/live_webcam.py --fpga COM4 --camera 0
```

Press `R` (or pass `--record-mp4`) to record `demo.mp4`. Omit `--fpga COM4` to run `rps_int8.onnx` on CPU.

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py uv venv -p 3.11
```

```bash
python cli/main.py uv pip install -r examples/RockPaperScissors/requirements.txt
```

```bash
python cli/main.py flash examples/RockPaperScissors/top.fs --board tang-primer-20k-ddr3
```

```bash
python cli/main.py uv run examples/RockPaperScissors/live_webcam.py --fpga COM4 --camera 0
```

</details>

## Rebuild From `rps_int8.onnx`

```bash
spinalml import examples/RockPaperScissors/rps_int8.onnx -o out/rps --pack --package examples.RockPaperScissors --board tang-primer-20k-ddr3
```

```bash
spinalml build out/rps/Model.scala --board tang-primer-20k-ddr3 -o out/rps/hw
```

```bash
spinalml flash out/rps/hw/top.fs --board tang-primer-20k-ddr3
```

```bash
spinalml uv run examples/RockPaperScissors/live_webcam.py --fpga COM4 --bundle out/rps --camera 0
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py import examples/RockPaperScissors/rps_int8.onnx -o out/rps --pack --package examples.RockPaperScissors --board tang-primer-20k-ddr3
```

```bash
python cli/main.py build out/rps/Model.scala --board tang-primer-20k-ddr3 -o out/rps/hw
```

```bash
python cli/main.py flash out/rps/hw/top.fs --board tang-primer-20k-ddr3
```

```bash
python cli/main.py uv run examples/RockPaperScissors/live_webcam.py --fpga COM4 --bundle out/rps --camera 0
```

</details>

## Retrain From Scratch (Optional)

Install the extra training dependencies in addition to `requirements.txt`:

```bash
spinalml uv pip install torch mediapipe onnx onnxscript
```

```bash
spinalml uv run examples/RockPaperScissors/capture_rps.py --camera 0
```

```bash
spinalml uv run examples/RockPaperScissors/train_rps.py
```

```bash
spinalml uv run examples/RockPaperScissors/quantize_onnx.py
```

<details>
<summary>Running from source (<code>python cli/main.py</code>)</summary>

```bash
python cli/main.py uv pip install torch mediapipe onnx onnxscript
```

```bash
python cli/main.py uv run examples/RockPaperScissors/capture_rps.py --camera 0
```

```bash
python cli/main.py uv run examples/RockPaperScissors/train_rps.py
```

```bash
python cli/main.py uv run examples/RockPaperScissors/quantize_onnx.py
```

</details>
