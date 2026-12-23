# Rock-Paper-Scissors on Tang Primer 20K (DDR3)

Real-time hand gesture recognition (`empty`, `rock`, `paper`, `scissors`) and bounding-box detection running on a Sipeed Tang Primer 20K (GW2A-18C, 128 MB DDR3).

![Tang Primer 20K Rock-Paper-Scissors Demo](demo.gif)

## Model & Hardware Stats

Input: 64x64 grayscale I8 (4,096 B) -> 6 Conv2d (4, 12, 16, 48, 64, 64) + MaxPool2d + Linear (1024 -> 128 -> 8) -> 8 I8 outputs (4 classes, 4 box * 10).  
Bundle: tang-primer-20k-ddr3, 1,500,000 baud, weights.bin = 648,832 B, DDR3 spill = 0 B, hardware test (37 val frames): 37/37 (100%), 75.6 ms RTT (13.2 FPS).

| Resource | Used | Capacity | Utilization |
| :--- | :---: | :---: | :---: |
| Logic (LUT4) | 12,823 | 20,736 | 61.8% |
| Registers (FF) | 6,528 | 15,552 | 42.0% |
| Block RAM (BSRAM) | 28 | 46 | 60.9% |
| DSP (MULT) | 23 | 48 | 47.9% |

| Clock Domain | Target | Max (nextpnr) | Margin |
| :--- | :---: | :---: | :---: |
| SoC (io_sys_clk) | 27.00 MHz | 48.71 MHz | +21.71 MHz |
| DDR3 Bridge (io_pclk) | 75.94 MHz | 97.16 MHz | +21.22 MHz |
| DDR3 PHY (io_fclk) | 303.77 MHz | 623.83 MHz | +320.06 MHz |

## Quick Start

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
```

```bash
pip install -r examples/RockPaperScissors/requirements.txt
```

Flash the pre-compiled bitstream and run the live camera demo:

```bash
python cli/main.py flash examples/RockPaperScissors/top.fs --board tang-primer-20k-ddr3
```

```bash
python examples/RockPaperScissors/live_webcam.py --fpga COM4 --camera 0
```

Press `R` (or pass `--record-mp4`) to record `demo.mp4`. Omit `--fpga COM4` to run `rps_int8.onnx` on CPU.

## Rebuild From `rps_int8.onnx`

```bash
python cli/main.py import examples/RockPaperScissors/rps_int8.onnx -o out/rps --calib calib_rps.npy --pack --package examples.RockPaperScissors --board tang-primer-20k-ddr3
```

```bash
python cli/main.py build out/rps/Model.scala --board tang-primer-20k-ddr3 -o out/rps/hw
```

```bash
python cli/main.py flash out/rps/hw/top.fs --board tang-primer-20k-ddr3
```

```bash
python examples/RockPaperScissors/live_webcam.py --fpga COM4 --bundle out/rps --camera 0
```

## Retrain From Scratch (Optional)

```bash
python examples/RockPaperScissors/capture_rps.py --camera 0
```

```bash
python examples/RockPaperScissors/train_rps.py
```

```bash
python examples/RockPaperScissors/quantize_onnx.py
```
