# Rock-Paper-Scissors on Tang Primer 20K (DDR3)

Real-time hand gesture recognition (`empty`, `rock`, `paper`, `scissors`) and bounding-box detection running on a Sipeed Tang Primer 20K (GW2A-18C, 128 MB DDR3).

![Tang Primer 20K Rock-Paper-Scissors Demo](demo.gif)

## Model & Hardware Stats

- Input: `64x64` grayscale (`I8`, `4,096 B`)
- Network: 6 `Conv2d` (`4 -> 12 -> 16 -> 48 -> 64 -> 64`) + `MaxPool2d` + `Linear(1024 -> 128 -> 8)`
- Output: `8` `I8` values (`[0..3]` class logits, `[4..7]` `[cx, cy, w, h] * 10`)
- Bitstream (`tang-primer-20k-ddr3`, `27 MHz`, `1,500,000` baud):
  - `12,823` LUT4 (`61.8%`), `6,528` FF (`42.0%`), `28` BSRAM (`60.9%`), `23` DSP (`47.9%`)
  - Clocks: `48.71 MHz` SoC (`27 MHz`), `97.16 MHz` `io_pclk` (`75.94 MHz`), `623.83 MHz` `io_fclk` (`303.77 MHz`)
  - Runtime bundle: `weights.bin` (`648,832 B`), `spill_bytes = 0`
- Hardware test (`COM4`, 37 validation frames vs ORT `rps_int8.onnx`): `37/37` (`100%`), `75.6 ms` RTT (`13.2 FPS`)

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r examples/RockPaperScissors/requirements.txt

python cli/main.py flash examples/RockPaperScissors/top.fs --board tang-primer-20k-ddr3
python examples/RockPaperScissors/live_webcam.py --fpga COM4 --camera 0
```

Press `R` (or pass `--record-mp4`) to record `demo.mp4`. Omit `--fpga COM4` to run `rps_int8.onnx` on CPU.

## Rebuild From `rps_int8.onnx`

```powershell
python cli/main.py import examples/RockPaperScissors/rps_int8.onnx -o out/rps --calib calib_rps.npy --pack --package examples.RockPaperScissors --board tang-primer-20k-ddr3
python cli/main.py build out/rps/Model.scala --board tang-primer-20k-ddr3 -o out/rps/hw
python cli/main.py flash out/rps/hw/top.fs --board tang-primer-20k-ddr3
python examples/RockPaperScissors/live_webcam.py --fpga COM4 --bundle out/rps --camera 0
```

## Retrain From Scratch (Optional)

```powershell
python examples/RockPaperScissors/capture_rps.py --camera 0
python examples/RockPaperScissors/train_rps.py
python examples/RockPaperScissors/quantize_onnx.py
```
