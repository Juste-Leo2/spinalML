import json
from pathlib import Path

from spinalml_cli.build_runner import (
    _compute_logic_slots,
    extract_pnr_resources,
    extract_yosys_resources,
)


def test_yosys_resources_separates_lut_alu_lutram(tmp_path: Path) -> None:
    synth = {
        "modules": {
            "Top": {
                "cells": {
                    "l1": {"type": "LUT4"},
                    "l2": {"type": "LUT3"},
                    "a1": {"type": "ALU"},
                    "a2": {"type": "ALU"},
                    "r1": {"type": "RAM16SDP4"},
                    "f1": {"type": "DFFCE"},
                    "b1": {"type": "DPB"},
                    "m1": {"type": "MULT18X18"},
                }
            }
        }
    }
    p = tmp_path / "synth.json"
    p.write_text(json.dumps(synth), encoding="utf-8")

    res = extract_yosys_resources(p, "Top")
    assert res["LUT4"] == 2
    assert res["PURE_LUT"] == 2
    assert res["ALU"] == 2
    assert res["LUTRAM"] == 1
    assert res["LUTRAM_SLOTS"] == 4
    assert res["SLOTS_ARE_COMBINED"] == 0
    assert _compute_logic_slots(res) == 8
    assert res["FF"] == 1
    assert res["BRAM"] == 1
    assert res["DSP"] == 1


def test_yosys_resources_generic_ice40_without_alu_or_lutram(tmp_path: Path) -> None:
    synth = {
        "modules": {
            "Top": {
                "cells": {
                    "l1": {"type": "SB_LUT4"},
                    "f1": {"type": "SB_DFF"},
                    "b1": {"type": "SB_RAM40_4K"},
                }
            }
        }
    }
    p = tmp_path / "synth.json"
    p.write_text(json.dumps(synth), encoding="utf-8")

    res = extract_yosys_resources(p, "Top")
    assert res["LUT4"] == 1
    assert res["ALU"] == 0
    assert res["WIDE_MUX"] == 0
    assert res["LUTRAM"] == 0
    assert _compute_logic_slots(res) == 1
    assert res["FF"] == 1
    assert res["BRAM"] == 1


def test_pnr_resources_extracts_alu_and_lutram_without_double_count(tmp_path: Path) -> None:
    rep = {
        "utilization": {
            "LUT4": {"used": 1000, "available": 20736},
            "ALU": {"used": 250, "available": 15552},
            "MUX2_LUT5": {"used": 40, "available": 10368},
            "RAM16SDP4": {"used": 50, "available": 648},
            "DFF": {"used": 800, "available": 15552},
            "BSRAM": {"used": 10, "available": 46},
            "MULT18X18": {"used": 4, "available": 48},
        },
        "fmax": {"host_clk": {"achieved": 60.0, "constraint": 27.0}},
    }
    p = tmp_path / "pnr_report.json"
    p.write_text(json.dumps(rep), encoding="utf-8")

    res, fmax, _ = extract_pnr_resources(p)
    assert res["LUT4"] == 1000
    assert res["SLOTS_ARE_COMBINED"] == 1
    assert "PURE_LUT" not in res
    assert res["ALU"] == 250
    assert res["ALU_CAP"] == 15552
    assert res["WIDE_MUX"] == 40
    assert res["LUTRAM"] == 50
    assert res["LUTRAM_SLOTS"] == 200
    assert res["LUTRAM_CAP"] == 648
    assert _compute_logic_slots(res) == 1000
    assert fmax == 60.0
