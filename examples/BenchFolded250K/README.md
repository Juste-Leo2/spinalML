# BenchFolded250K (Tang Primer 20K DDR3 Hardware Validation)

Synthetic I8 benchmark (~264 KiB of weights in DDR3, compact Tang Primer 20K profile) validating the full GemmFoldedEngine pipeline on real silicon:
- Conv2D (4 -> 16, k=3, multi-M tiling: 36 > 32) with fused ReLU
- MaxPool2D (2x2) and Flatten
- Linear (144 -> 256) with fused ReLU (multi-N and multi-K tiling)
- Linear (256 -> 256) with fused ReLU -> Linear (256 -> 256) -> residual Add(6, 9)
- Linear (256 -> 256) with fused ReLU -> Linear (256 -> 16)
- Compact synchronous instruction ROM (8 passes) with hardware (n, m, k) tile loops per GEMM layer
- Runtime loading of weights.bin from DDR3 over 128-bit AXI4 (115200 baud)

> Note: no .fs bitstream is tracked in this directory. It is regenerated locally in hw_build/tang-primer-20k-ddr3/top.fs (~7.1 MiB).

## Files
- Model.scala: model definition (EngineConfig.GemmFolded.tang20kCompact, I8, input 8x8x4, output 16).
- test_fpga.py: bit-exact NumPy replica (RNE shift, clamp_i8, wrap_i8) and UART host client (V, W, C, S, R commands).
- weights.bin (270,208 bytes): tiled weight blob packed by FoldedWeightPacker (16-byte aligned), also unpacked directly by test_fpga.py for the NumPy replica.
- config.json: runtime metadata, DDR3 addresses, layer geometries, biases, multipliers/shifts, test input, and Scala golden outputs.

## Reproducibility

### 1. Check the NumPy replica offline
```powershell
.\.venv\Scripts\python.exe examples\BenchFolded250K\test_fpga.py --check-only
```

### 2. Compile and generate the bitstream
Pass --out-count 16 --soc explicitly (until cli/spinalml_cli/board.py line 204 is fixed: re.search currently picks the first outFeatures = 256 instead of the last 16).

```powershell
.\.venv\Scripts\python.exe cli\main.py compile examples\BenchFolded250K\Model.scala --board tang-primer-20k-ddr3 --out-count 16 --soc
.\.venv\Scripts\python.exe cli\main.py build rtl --board tang-primer-20k-ddr3
```

### 3. Flash and verify on Tang Primer 20K
```powershell
.\.venv\Scripts\python.exe cli\main.py flash hw_build\tang-primer-20k-ddr3\top.fs --board tang-primer-20k-ddr3
.\.venv\Scripts\python.exe examples\BenchFolded250K\test_fpga.py --port COM8 --repeat 5
```

## Measured Results (2026-12-19, GW2A-LV18PG256C8/I7, feat/folded-instr-scaling)

### Resource Utilization (nextpnr-himbaechel)
| Resource | Used | Capacity | Utilization |
| --- | ---: | ---: | ---: |
| LUT4 | 14,327 | 20,736 | 69.1% |
| FF | 6,257 | 15,552 | 40.2% |
| BSRAM | 20 | 46 | 43.5% |
| MULT18X18 | 16 | 48 | 33.3% |

### Clock Frequencies and Margins (pnr_report.json)
| Clock domain | Hardware target | SDC constraint | Measured Fmax | Margin vs target |
| --- | ---: | ---: | ---: | ---: |
| sys_clk (ML engine + UART SoC) | 27.00 MHz | 12.00 MHz | **38.10 MHz** | **+11.10 MHz** |
| ddr3.area_bridge.io_pclk | 75.94 MHz | 75.94 MHz | **98.48 MHz** | **+22.54 MHz** |
| ddr3.area_ctrl.io_fclk | 303.77 MHz | 303.77 MHz | **347.95 MHz** | **+44.18 MHz** |

### On-Board Verification (COM8 @ 115200 baud)
- Flash SRAM: 4.0 s
- Upload weights.bin: 270,208 B in 22.6 s (11.7 KiB/s)
- run 0: **PASS**, max_diff = 0, 813.0 ms (includes initial post-upload latency)
- run 1: **PASS**, max_diff = 0, 15.0 ms
- run 2: **PASS**, max_diff = 0, 31.0 ms
- run 3: **PASS**, max_diff = 0, 31.0 ms
- run 4: **PASS**, max_diff = 0, 15.0 ms
- Total: **5/5 bit-exact (80/80 values matching NumPy and Scala)**
