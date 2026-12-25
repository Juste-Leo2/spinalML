# Getting Started with SpinalML

SpinalML turns a neural network into synthesizable Verilog and a ready-to-flash FPGA bitstream.
You can start from an ONNX file or write a small Scala model using the PyTorch-like `Accelerator` API.

---

## 1. Two Ways to Start

| Starting from | Command | What it produces |
| :--- | :--- | :--- |
| **ONNX model** | `python cli/main.py import model.onnx --calib calib.npy --pack --board tang-primer-20k` | `Model.scala`, quantized weights, and `config.json` |
| **Scala model** | `python cli/main.py build MyModel.scala --board tang-primer-20k` | Verilog, SoC wrapper, and FPGA bitstream (`top.fs`) |

No manual Python or EDA toolchain install is required: `python cli/main.py` sets everything up automatically on first run. Run `python cli/main.py -h` for the full command list.

---

## 2. Minimal Model Template (`MyModel.scala`)

This example uses the `GemmFolded` engine (recommended for FPGAs, since it reuses one compute core across layers instead of duplicating hardware per layer):

```scala
import spinal.core._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes._
import spinalML.engine.EngineConfig
import spinalML.nn._

case class MyModel(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 64, idWidth = 4),
  override val engineConfig: EngineConfig = EngineConfig.GemmFolded.tang20kCompact
) extends Accelerator(
  dataType = I8(),
  inputShape = Seq(28, 28, 1),
  modelSpec = Seq(
    Conv2D(inChannels = 1, outChannels = 2, kernelSize = 5, customWeightType = Some(I4())),
    ReLU(),
    MaxPool2D(poolSize = 2, stride = 2),
    Flatten(),
    Linear(inFeatures = 288, outFeatures = 10, customWeightType = Some(I4()))
  ),
  axiConfig = axiConfig,
  engineConfig = engineConfig
)
```

No `App` object or manual Verilog wrapper is needed. The CLI elaborates the class and wraps it in the SoC automatically.

---

## 3. Core CLI Commands

| Step | Command | Purpose |
| :--- | :--- | :--- |
| Simulate | `python cli/main.py test MyModel.scala` | Cycle-accurate Verilator test against the software oracle |
| Compile RTL | `python cli/main.py compile MyModel.scala -o verilog/` | Emit standalone Verilog |
| Build bitstream | `python cli/main.py build MyModel.scala --board tang-primer-20k` | Yosys synthesis, nextpnr place & route, bitstream packing |
| Flash FPGA | `python cli/main.py flash --board tang-primer-20k` | Program the board SRAM over USB |

---

## 4. Key Building Blocks

| Concept | Options | Notes |
| :--- | :--- | :--- |
| Execution engine | `EngineConfig.GemmFolded.*` (default focus), `dataflow` | Folded keeps area bounded across layers; spatial duplicates hardware per layer |
| Integer types | `I4()`, `I8()`, `I16()`, `I32()` | Common choice for compact FPGA models (`W4A8` = `I8` activations, `I4` weights) |
| Float types | `FP8`, `BF16` | Supported for floating-point layers and mixed-precision flows |
| Memory target | BRAM (`tang-primer-20k`) or DDR3 (`tang-primer-20k-ddr3`) | Selected via `--board` |

---

## 5. Skip Connections (`DagGraph`)

For non-linear topologies (residual `add`, branch `concat`), pass `modelGraph` instead of `modelSpec` to `Accelerator`:

```scala
modelGraph = Some(DagGraph(Seq(8, 8, 4)) { x =>
  val y = x.conv2d(outChannels = 4, kernelSize = 3, padding = 1).relu()
  x.add(y) // or x.concat(y, axis = -1)
})
```

---

## 6. Next Steps

- [Operations Reference](opsDocs.md) - Supported layers and math operations.
- [Examples](../examples/) - Complete hardware demos (`Mnist`, `RockPaperScissors`).
