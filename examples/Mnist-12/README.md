# MNIST-12 ONNX Model

Source: https://huggingface.co/onnxmodelzoo/mnist-12

## File details

- File: `mnist-12.onnx` (26,143 bytes on disk, 24,008 bytes initializers)
- SHA-256: `5C688690F8BACF667D4C2074AF5AD0646CA328D7AB03ECCF944A65B320171BDD`
- Producer / Graph: `CNTK` (`CNTKGraph`), IR v7, opset `ai.onnx` v12
- Nodes: 12
- Input: `Input3` `[1, 1, 28, 28]` (`FLOAT`)
- Output: `Plus214_Output_0` `[1, 10]` (`FLOAT`)

## Verification

Validated with `onnx.checker.check_model` and `onnxruntime` CPU.
`spinalML import` canonicalizes all 12 ONNX nodes into 8 SpinalML ops (`Conv x2 (padding=2)`, `ReLU x2`, `MaxPool x2`, `Flatten`, `Gemm`) with 0 warnings and packs `weights.bin` (`52,576 B`, `spill_bytes = 0`).

## End-to-end FPGA reproduction (Tang Primer 20K DDR3)

Run from the repository root (`E:\spinalML`):

```powershell
# 1. Create a sample calibration file [32, 1, 28, 28] float32 in [0.0, 1.0]
#    (replace with real normalized MNIST digits for meaningful digit accuracy)
New-Item -ItemType Directory -Force out\mnist12 | Out-Null
& "C:\Users\leona\.spinalml_tools\.venv\Scripts\python.exe" -c "import numpy as np; np.save('out/mnist12/calib_mnist.npy', np.random.default_rng(0).uniform(0, 1, (32, 1, 28, 28)).astype(np.float32))"

# 2. Import ONNX -> Model.scala + config.json + weights.bin (calibrated INT8 PTQ)
.\.venv\Scripts\python.exe cli\main.py import examples\Mnist-12\mnist-12.onnx -o out\mnist12 --calib out\mnist12\calib_mnist.npy --pack --package examples.Mnist12 --board tang-primer-20k-ddr3

# 3. Synthesize, place & route, and pack the bitstream (.fs)
.\.venv\Scripts\python.exe cli\main.py build out\mnist12\Model.scala --board tang-primer-20k-ddr3 -o out\mnist12\hw

# 4. Flash bitstream to SRAM
.\.venv\Scripts\python.exe cli\main.py flash out\mnist12\hw\top.fs --board tang-primer-20k-ddr3

# 5. Verify NumPy INT8 replica offline
.\.venv\Scripts\python.exe examples\Mnist-12\test_fpga.py --check-only

# 6. Upload weights.bin (~4.5 s at 115200 baud) and verify bit-exact on-board
.\.venv\Scripts\python.exe examples\Mnist-12\test_fpga.py --port COM8 --repeat 5

# 7. Launch interactive Gradio drawing interface (FPGA vs NumPy side-by-side)
.\.venv\Scripts\python.exe examples\Mnist-12\test_fpga.py --ui --port COM8
```

Note: you can run step 2 without `--calib` for structural testing, but the conservative uncalibrated L1 scale crushes logits to zero. Regenerating `weights.bin` with `--calib` does not require rebuilding `top.fs`.

To inspect compatibility only:

```powershell
.\.venv\Scripts\python.exe cli\main.py import examples\Mnist-12\mnist-12.onnx --check
```
