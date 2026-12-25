# FPGA Board Roadmap

Board compatibility matrix for SpinalML's open-source **Yosys + nextpnr** toolchain.  
Want to add or test a board? Check [**CONTRIBUTING.md**](../CONTRIBUTING.md).

**Status:** ✅ Supported · 🟡 Partial · ❌ Not supported

---

## Supported & Compatible Boards (`nextpnr`)

| Vendor | Board | FPGA Device | Toolchain / Programmer | Target Slug | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Gowin** | **Sipeed Tang Primer 20K** | GW2A-LV18PG256C8/I7 | Yosys + nextpnr-himbaechel / openFPGALoader | `tang-primer-20k`, `tang-primer-20k-ddr3` | ✅ |
| Gowin | Sipeed Tang Nano 20K | GW2A-LV18QN88 | Yosys + nextpnr-himbaechel / openFPGALoader | `tang-nano-20k` | ❌ |
| Gowin | Sipeed Tang Nano 9K | GW1NR-LV9QN88PC6/I5 | Yosys + nextpnr-himbaechel / openFPGALoader | `tang-nano-9k` | ❌ |
| Gowin | Sipeed Tang Mega 138K | GW5AST-LV138FPG676A | Yosys + nextpnr-himbaechel / openFPGALoader | `tang-mega-138k` | ❌ |
| **AMD / Xilinx** | Digilent Arty A7-35T / 100T | Artix-7 (XC7A35T / XC7A100T) | Yosys + nextpnr-xilinx / openFPGALoader | `arty-a7` | ❌ |
| AMD / Xilinx | Digilent Basys 3 | Artix-7 (XC7A35T) | Yosys + nextpnr-xilinx / openFPGALoader | `basys3` | ❌ |
| **Lattice** | Lattice ECP5 (e.g. Colorlight 5A-75B) | LFE5U-25F / 45F / 85F | Yosys + nextpnr-ecp5 / openFPGALoader | `ecp5` | ❌ |
| Lattice | Lattice iCE40 UltraPlus (iCEBreaker) | iCE40UP5K-SG48 | Yosys + nextpnr-ice40 / iceprog | `ice40-up5k` | ❌ |

---

## Excluded for Now (No Open-Source `nextpnr` Flow)

For now, this roadmap only lists targets that can be built end-to-end with open-source **Yosys + nextpnr**. Targets requiring proprietary vendor suites are postponed:

- **Intel / Altera** (e.g. Terasic DE10-Lite MAX 10, DE10-Nano Cyclone V) — requires Intel Quartus (no `nextpnr` backend for MAX 10; `nextpnr-mistral` for Cyclone V remains experimental).
- **AMD / Xilinx UltraScale+ & Zynq PS-PL SoCs** (e.g. Kria KV260, PYNQ-Z2) — requires Vivado / proprietary PS-PL integration rather than standalone `nextpnr`.
