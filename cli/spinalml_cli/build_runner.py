# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

import os
import re
import sys
import time
import json
import shutil
import subprocess
import typer
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.spinner import Spinner
from rich.text import Text

from .config import CLI_DIR, DEFAULT_BOARD, TOOLS_DIR, get_bin_path, get_project_root
from .board import load_board_config, resolve_constraints_file, parse_frequency
from .patches import apply_toolchain_patches


console = Console(legacy_windows=False)

def get_eda_env() -> Dict[str, str]:
    """Sets up the environment variables for OSS CAD Suite tools on Windows and Linux."""
    env = os.environ.copy()
    oss_bin = TOOLS_DIR / "oss-cad-suite" / "bin"
    oss_lib = TOOLS_DIR / "oss-cad-suite" / "lib"
    w64_bin = TOOLS_DIR / "w64devkit" / "bin"

    new_paths = []
    if oss_bin.exists():
        new_paths.append(str(oss_bin))
    if oss_lib.exists():
        new_paths.append(str(oss_lib))
    if w64_bin.exists():
        new_paths.append(str(w64_bin))

    existing_path = env.get("PATH", "") or env.get("Path", "")
    combined_path = os.pathsep.join(new_paths) + os.pathsep + existing_path
    env["PATH"] = combined_path
    env["Path"] = combined_path
    return env

def detect_top_module(v_files: List[Path], preferred_top: Optional[str] = None) -> Tuple[str, List[str]]:
    """
    Scans Verilog files to detect the top-level module and its port names.
    Prioritizes:
    1. preferred_top (if explicitly passed)
    2. UartSoC
    3. top
    4. First module declaration found
    """
    module_regex = re.compile(r'^\s*module\s+(\w+)\s*(?:#\s*\([^)]*\)\s*)?\s*\((.*?)\);', re.MULTILINE | re.DOTALL)
    modules: Dict[str, List[str]] = {}

    for vf in v_files:
        try:
            content = vf.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for match in module_regex.finditer(content):
            mod_name = match.group(1)
            port_block = match.group(2)
            ports = []
            for line in port_block.split(','):
                line = re.sub(r'//.*', '', line).strip()
                m_port = re.search(r'(?:input|output|inout)\s+(?:(?:wire|reg)\s+)?(?:\[[^\]]+\]\s*)?(\w+)', line)
                if m_port:
                    ports.append(m_port.group(1))
            modules[mod_name] = ports

    if preferred_top and preferred_top in modules:
        return preferred_top, modules[preferred_top]

    if "UartSoC" in modules:
        return "UartSoC", modules["UartSoC"]
    if "top" in modules:
        return "top", modules["top"]

    if modules:
        first_mod = list(modules.keys())[0]
        return first_mod, modules[first_mod]

    return preferred_top or "top", []

def filter_unique_verilog_files(v_files: List[Path], top_module: str) -> List[Path]:
    """
    Selects Verilog files to pass to Yosys, avoiding duplicate module definitions across files.
    Prioritizes the file containing the top-level module (e.g. UartSoC.v or top.v),
    and only includes additional files if they define new modules not already defined.
    """
    if len(v_files) <= 1:
        return v_files

    module_regex = re.compile(r'^\s*module\s+(\w+)', re.MULTILINE)
    file_modules: Dict[Path, List[str]] = {}

    for vf in v_files:
        try:
            content = vf.read_text(encoding="utf-8", errors="ignore")
            mods = module_regex.findall(content)
            file_modules[vf] = mods
        except Exception:
            file_modules[vf] = []

    def sort_key(vf: Path) -> int:
        mods = file_modules.get(vf, [])
        if top_module in mods:
            return 0
        if vf.stem == top_module:
            return 0
        return 1

    sorted_files = sorted(v_files, key=sort_key)
    selected: List[Path] = []
    defined_modules = set()

    for vf in sorted_files:
        mods = file_modules.get(vf, [])
        new_mods = set(mods) - defined_modules
        if new_mods or not defined_modules:
            selected.append(vf)
            defined_modules.update(mods)

    return selected if selected else v_files

BRAM_CELL_TYPES = frozenset({
    "DP", "DPB", "DPX9", "DPX9B",
    "SP", "SPX9", "SPX9B",
    "SDP", "SDPB", "SDPX9", "SDPX9B",
    "pROM", "pROMX9", "BSRAM",
    "SB_RAM40_4K", "DP16KD", "RAMB18E1", "RAMB36E1",
})

# Physical LUT-slot footprint per distributed-RAM primitive across FPGA families.
LUTRAM_SLOT_COSTS: Dict[str, int] = {
    "RAM16SDP4": 4,
    "RAM16SDP2": 2,
    "RAM16SDP1": 1,
    "RAM16S4": 4,
    "RAM16S2": 2,
    "RAM16S1": 1,
    "TRELLIS_DPR16X4": 2,
    "RAM32X1D": 2,
    "RAM32M": 4,
    "RAM64X1D": 4,
}

# Wide-MUX primitive names across FPGA families (informative sub-row only).
WIDE_MUX_CELL_TYPES = frozenset({
    "MUX2_LUT5", "MUX2_LUT6", "MUX2_LUT7", "MUX2_LUT8",
    "PFUMX", "L6MUX21", "MUXF7", "MUXF8",
})


def _compute_logic_slots(resources: Dict[str, int]) -> int:
    """Computes unified logic-slot usage without double-counting when nextpnr already combines ALU/LUTRAM."""
    if resources.get("SLOTS_ARE_COMBINED", 0):
        return resources.get("LUT4", resources.get("LUT", 0))
    return (
        resources.get("LUT4", resources.get("LUT", 0))
        + resources.get("ALU", 0)
        + resources.get("LUTRAM_SLOTS", 0)
    )


def _accumulate_yosys_cell(ctype: str, res: Dict[str, float]) -> None:
    if ctype == "ALU":
        res["ALU"] += 1
    elif ctype in LUTRAM_SLOT_COSTS:
        res["LUTRAM"] += 1
        res["LUTRAM_SLOTS"] += LUTRAM_SLOT_COSTS[ctype]
    elif ctype in WIDE_MUX_CELL_TYPES:
        res["WIDE_MUX"] += 1
    elif ctype in ("LUT1", "LUT2", "LUT3", "LUT4", "SB_LUT4") or ctype.startswith("LUT"):
        res["LUT4"] += 1
    elif ctype.startswith("DFF") or ctype.startswith("FD") or ctype.startswith("SB_DFF"):
        res["FF"] += 1
    elif ctype in BRAM_CELL_TYPES:
        res["BRAM"] += 2 if ctype == "RAMB36E1" else 1
    elif "MULT" in ctype or "DSP" in ctype:
        res["DSP"] += 0.5 if ctype == "MULT9X9" else 1


def extract_yosys_resources(synth_json_path: Path, top_module: str) -> Dict[str, int]:
    """
    Extracts cell utilization from Yosys JSON netlist (synth.json).
    Separates pure LUTs, ALU/carry cells, wide MUXes, and distributed RAM (LUTRAM) when present.
    """
    res: Dict[str, float] = {
        "LUT4": 0, "PURE_LUT": 0, "ALU": 0, "WIDE_MUX": 0,
        "LUTRAM": 0, "LUTRAM_SLOTS": 0, "SLOTS_ARE_COMBINED": 0,
        "FF": 0, "BRAM": 0, "DSP": 0,
    }
    if not synth_json_path.exists():
        return {k: int(v) for k, v in res.items()}

    try:
        with open(synth_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        modules = data.get("modules", {})
        top_data = modules.get(top_module) or modules.get(f"\\{top_module}") or (list(modules.values())[0] if modules else {})
        for c_info in top_data.get("cells", {}).values():
            _accumulate_yosys_cell(c_info.get("type", ""), res)
        res["PURE_LUT"] = res["LUT4"]
    except Exception:
        pass

    return {k: int(round(v)) for k, v in res.items()}

def extract_pnr_resources(pnr_report_path: Path) -> Tuple[Dict[str, int], Optional[float], List[Dict[str, Any]]]:
    """
    Extracts cell utilization, primary Fmax, and all clock reports from nextpnr JSON (pnr_report.json).
    Uses exact key matches to avoid partial string matching (e.g. MUX2_LUT8 overwriting LUT4).
    """
    res: Dict[str, int] = {}
    fmax: Optional[float] = None
    clocks: List[Dict[str, Any]] = []
    if not pnr_report_path.exists():
        return res, fmax, clocks

    try:
        with open(pnr_report_path, "r", encoding="utf-8") as rf:
            rep_data = json.load(rf)
            util = rep_data.get("utilization", {})

            if "LUT4" in util:
                res["LUT4"] = util["LUT4"].get("used", 0)
                res["SLOTS_ARE_COMBINED"] = 1
            elif "LUT" in util:
                res["LUT4"] = util["LUT"].get("used", 0)
                res["SLOTS_ARE_COMBINED"] = 0

            res.pop("PURE_LUT", None)

            if "DFF" in util:
                res["FF"] = util["DFF"].get("used", 0)
            elif "FF" in util:
                res["FF"] = util["FF"].get("used", 0)

            if "BSRAM" in util:
                res["BRAM"] = util["BSRAM"].get("used", 0)
            elif "BRAM" in util:
                res["BRAM"] = util["BRAM"].get("used", 0)

            if "ALU" in util:
                res["ALU"] = util["ALU"].get("used", 0)
                if "available" in util["ALU"]:
                    res["ALU_CAP"] = util["ALU"]["available"]

            wide_mux_used = sum(util[t].get("used", 0) for t in WIDE_MUX_CELL_TYPES if t in util)
            if wide_mux_used > 0:
                res["WIDE_MUX"] = wide_mux_used

            lutram_used = 0
            lutram_slots = 0
            lutram_cap = 0
            for ram_type, slot_cost in LUTRAM_SLOT_COSTS.items():
                if ram_type in util:
                    entry = util[ram_type]
                    used = entry.get("used", 0)
                    lutram_used += used
                    lutram_slots += used * slot_cost
                    lutram_cap = max(lutram_cap, entry.get("available", 0))
            if lutram_used > 0 or lutram_cap > 0:
                res["LUTRAM"] = lutram_used
                res["LUTRAM_SLOTS"] = lutram_slots
                if lutram_cap > 0:
                    res["LUTRAM_CAP"] = lutram_cap

            dsp_total = 0.0
            if "MULT18X18" in util:
                dsp_total += util["MULT18X18"].get("used", 0)
            if "MULT9X9" in util:
                dsp_total += util["MULT9X9"].get("used", 0) * 0.5
            if "DSP" in util:
                dsp_total += util["DSP"].get("used", 0)
            res["DSP"] = int(round(dsp_total))

            fmax_dict = rep_data.get("fmax", {})
            for clk_name, clk_data in fmax_dict.items():
                if isinstance(clk_data, dict) and "achieved" in clk_data:
                    achieved = float(clk_data["achieved"])
                    constraint = clk_data.get("constraint")
                    clocks.append({
                        "name": clk_name,
                        "achieved": achieved,
                        "constraint": float(constraint) if constraint is not None else None,
                    })
                    is_host_out = ("hostPll.io_clkout" in clk_name) or (clk_name == "host_clk")
                    if fmax is None or is_host_out:
                        fmax = achieved
    except Exception:
        pass

    return res, fmax, clocks

def _parse_board_cst(cst_text: str) -> Dict[str, Dict[str, str]]:
    """Parses a board .cst into {board_signal: {"pin": ..., "attrs": ...}}.

    Reads IO_LOC "sig" PIN; and re-attaches the signal's IO_PORT attributes
    (IO_TYPE/PULL_MODE/...) so the adapted file inherits board data, not defaults.
    """
    pins: Dict[str, Dict[str, str]] = {}
    for m in re.finditer(r'IO_LOC\s+"([^"]+)"\s+(\S+)\s*;', cst_text):
        pins.setdefault(m.group(1), {})["pin"] = m.group(2).rstrip(";")
    for m in re.finditer(r'IO_PORT\s+"([^"]+)"\s+([^;]*);', cst_text):
        pins.setdefault(m.group(1), {})["attrs"] = m.group(2).strip()
    return {sig: v for sig, v in pins.items() if "pin" in v}


def _alias_key(name: str) -> str:
    """Convention key: lowercase alphanumerics only (io_resetN -> ioresetn)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _alias_variants(port: str):
    """Lookup keys for a top port: full key, then with a leading io- prefix stripped."""
    k = _alias_key(port)
    yield k
    if k.startswith("io") and len(k) > 2:
        yield k[2:]


def adapt_constraints_for_ports(original_cst: Optional[Path], ports: List[str], target_cst: Path):
    """Generic engine: adapts the BOARD .cst to the top module's actual port names.

    Data (pins, IO_TYPE, pull, INS_LOC, CLOCK_LOC) comes from the board .cst itself;
    only name resolution is conventional (exact match first, then alias key: io_-prefix
    and case/underscore agnostic, e.g. io_uartRx -> uart_rx), supporting both scalar
    signals and bit-indexed buses (e.g. DDR3_A[0] for vector port DDR3_A).
    - Every top port resolving to board signal(s) is emitted with board pin+attrs.
    - Non-pin placement/clock routing directives (INS_LOC / CLOCK_LOC) are preserved.
    - Top ports with no board signal: loud warning (left unconstrained, as before).
    - No top port resolving to the board clock: loud error (unbuildable).
    """
    if not original_cst or not original_cst.exists():
        return

    cst_text = original_cst.read_text(encoding="utf-8", errors="ignore")
    board_pins = _parse_board_cst(cst_text)
    if not board_pins:
        console.print(f"[bold red]Error:[/] no IO_LOC found in board constraints {original_cst}.")
        raise typer.Exit(code=1)

    extra_directives = [
        line.strip()
        for line in cst_text.splitlines()
        if re.match(r'^\s*(?:INS_LOC|CLOCK_LOC)\b', line)
    ]

    # Group scalar ("clk") and bus ("DDR3_A[13]") board signals by base name.
    base_entries: Dict[str, List[Tuple[str, str]]] = {}
    for sig in board_pins:
        m_idx = re.match(r'^(.*?)(\[\d+\])$', sig)
        base, idx = (m_idx.group(1), m_idx.group(2)) if m_idx else (sig, "")
        base_entries.setdefault(base, []).append((idx, sig))

    by_alias: Dict[str, str] = {}
    for base in base_entries:
        by_alias.setdefault(_alias_key(base), base)

    adapted_lines = [
        "// Auto-adapted physical constraints for top module ports",
        "// Generated by SpinalML build engine (data: board .cst, names: top module)",
    ]
    unmapped: List[str] = []
    clk_mapped = False
    for port in ports:
        base = port if port in base_entries else None
        if base is None:
            for variant in _alias_variants(port):
                if variant in by_alias:
                    base = by_alias[variant]
                    break
        if base is not None and _alias_key(port) != _alias_key(base):
            console.print(f"[dim]CST alias: top port '{port}' -> board signal '{base}'[/dim]")
        if base is None:
            unmapped.append(port)
            continue
        for idx, sig in base_entries[base]:
            port_sig = f"{port}{idx}"
            pin = board_pins[sig]["pin"]
            attrs = board_pins[sig].get("attrs", "")
            adapted_lines.append(f'IO_LOC "{port_sig}" {pin};')
            if attrs:
                adapted_lines.append(f'IO_PORT "{port_sig}" {attrs};')
        if _alias_key(base) in ("clk", "sysclk"):
            clk_mapped = True

    if extra_directives:
        adapted_lines.append("// Placement and clock routing directives preserved from board .cst")
        adapted_lines.extend(extra_directives)

    if unmapped:
        console.print(f"[bold yellow]Warning:[/] top ports with no board pin, left unconstrained: "
                      f"{', '.join(unmapped)}")
    if not clk_mapped:
        console.print(f"[bold red]Error:[/] no top port resolves to the board clock signal.")
        raise typer.Exit(code=1)

    target_cst.write_text("\n".join(adapted_lines) + "\n", encoding="utf-8")

def format_progress_bar(used: int, capacity: int, width: int = 10) -> str:
    """Generates an ASCII/Unicode progress bar with usage percentage."""
    if capacity <= 0:
        return f"{used:,}"
    pct = (used / capacity) * 100
    filled = int(round((used / capacity) * width))
    filled = max(0, min(width, filled))
    bar = "█" * filled + "░" * (width - filled)
    return f"{pct:5.1f} % [{bar}]"

def _build_logic_subrows(resources: Dict[str, int]) -> List[Tuple[str, int, str]]:
    """Builds informative sub-rows for logic breakdown (empty for simple LUT-only FPGAs)."""
    items: List[Tuple[str, int, str]] = []
    if not resources.get("SLOTS_ARE_COMBINED", 0) and resources.get("PURE_LUT", 0) > 0:
        items.append(("Pure LUTs", resources["PURE_LUT"], "included"))
    if resources.get("ALU", 0) > 0:
        cap = resources.get("ALU_CAP", 0)
        note = f"of {cap:,}" if cap > 0 else "included"
        items.append(("Carry (ALU)", resources["ALU"], note))
    if resources.get("WIDE_MUX", 0) > 0:
        items.append(("Wide MUX", resources["WIDE_MUX"], "mux cells"))
    if resources.get("LUTRAM", 0) > 0:
        cap = resources.get("LUTRAM_CAP", 0)
        slots = resources.get("LUTRAM_SLOTS", 0)
        if cap > 0:
            note = f"of {cap:,} ({slots:,} slots)" if slots > 0 else f"of {cap:,}"
        else:
            note = f"{slots:,} slots incl." if slots > 0 else "included"
        items.append(("Dist. RAM", resources["LUTRAM"], note))
    if len(items) == 1 and items[0][0] == "Pure LUTs":
        return []
    return items


def _add_capacity_row(table: Table, name: str, used: int, cap: int) -> None:
    if cap > 0:
        pct = (used / cap) * 100
        bar = format_progress_bar(used, cap, width=8)
        status = "[bold red]OVER[/bold red]" if pct > 100 else ("[bold yellow]WARN[/bold yellow]" if pct > 85 else "[bold green]OK[/bold green]")
        table.add_row(name, f"{used:,}", f"{cap:,}", bar, status)
    else:
        table.add_row(name, f"{used:,}", "N/A", f"{used:,}", "[green]OK[/green]")


def render_resource_table(title: str, board_cfg: Dict[str, Any], resources: Dict[str, int]) -> None:
    """Renders a unified, FPGA-generic Rich utilization table for Yosys and nextpnr reports."""
    limits = board_cfg.get("limits", {})
    lut_cap = limits.get("lut", 0)
    slots_used = _compute_logic_slots(resources)
    subrows = _build_logic_subrows(resources)
    slots_label = "Logic Slots" if (resources.get("SLOTS_ARE_COMBINED", 0) or not subrows) else "Logic Slots (est.)"

    table = Table(title=title, show_header=True, header_style="bold magenta", padding=(0, 1))
    table.add_column("Resource", style="cyan", no_wrap=True)
    table.add_column("Used", justify="right", no_wrap=True)
    table.add_column("Capacity", justify="right", no_wrap=True)
    table.add_column("Utilization", no_wrap=True)
    table.add_column("Status", justify="center", no_wrap=True)

    _add_capacity_row(table, slots_label, slots_used, lut_cap)
    for idx, (label, used, note) in enumerate(subrows):
        branch = "└─" if idx == len(subrows) - 1 else "├─"
        table.add_row(f"[dim]  {branch} {label}[/dim]", f"[dim]{used:,}[/dim]", "[dim]-[/dim]", f"[dim]{note}[/dim]", "[dim]-[/dim]")

    _add_capacity_row(table, "Registers (FF)", resources.get("FF", resources.get("DFF", 0)), limits.get("ff", 0))
    _add_capacity_row(table, "Block RAM", resources.get("BRAM", resources.get("BSRAM", 0)), limits.get("bram", 0))
    _add_capacity_row(table, "DSP (MULT)", resources.get("DSP", resources.get("MULT", 0)), limits.get("dsp", 0))
    console.print(table)


def check_synth_limits(board_cfg: Dict[str, Any], resources: Dict[str, int], ignore_limits: bool) -> bool:
    """Returns True if build may proceed to nextpnr. Hard-fails on BRAM/DSP overflow unless ignore_limits."""
    limits = board_cfg.get("limits", {})
    hard_checks = [
        ("Block RAM (BSRAM)", resources.get("BRAM", 0), limits.get("bram", 0)),
        ("DSP (MULT)", resources.get("DSP", 0), limits.get("dsp", 0)),
    ]
    soft_checks = [
        ("Logic Slots (est.)", _compute_logic_slots(resources), limits.get("lut", 0)),
        ("Registers (FF)", resources.get("FF", 0), limits.get("ff", 0)),
    ]
    for label, used, cap in soft_checks:
        if cap > 0 and used > cap:
            console.print(f"[bold yellow]Warning:[/bold yellow] Yosys {label} estimate ({used:,}/{cap:,}) exceeds capacity - nextpnr will attempt packing.")

    over_hard = [(label, used, cap) for label, used, cap in hard_checks if cap > 0 and used > cap]
    if not over_hard:
        return True

    details = ", ".join(f"{label} {used:,}/{cap:,}" for label, used, cap in over_hard)
    if ignore_limits:
        console.print(f"[bold yellow]Warning:[/bold yellow] Exceeded hard capacity ({details}), continuing due to --ignore-limits.")
        return True

    console.print(f"[bold red]Aborting before nextpnr:[/bold red] Yosys estimate exceeds device capacity ({details}).")
    console.print("Use --ignore-limits to force nextpnr anyway.")
    return False


def render_clock_table(clocks: List[Dict[str, Any]], fallback_target_mhz: float) -> None:
    """Renders target vs achieved Fmax for every clock domain reported by nextpnr."""
    clk_table = Table(title="Clock Timing Summary (MHz)", show_header=True, header_style="bold blue", padding=(0, 1))
    clk_table.add_column("Clock", style="cyan", no_wrap=True)
    clk_table.add_column("Target", justify="right", no_wrap=True)
    clk_table.add_column("Fmax", justify="right", no_wrap=True)
    clk_table.add_column("Slack", justify="right", no_wrap=True)
    clk_table.add_column("Status", justify="center", no_wrap=True)

    for clk in clocks:
        target = clk.get("constraint")
        eff_target = target if target is not None else fallback_target_mhz
        achieved = clk["achieved"]
        slack = achieved - eff_target
        target_str = f"{target:.2f}" if target is not None else f"~{fallback_target_mhz:.2f}"
        slack_str = f"{slack:+.2f}"
        status = "[bold green]MET[/bold green]" if slack >= 0 else "[bold red]FAIL[/bold red]"
        clk_table.add_row(clk["name"], target_str, f"{achieved:.2f}", slack_str, status)
    console.print(clk_table)


def render_final_report(
    board_cfg: Dict[str, Any],
    top_module: str,
    resources: Dict[str, int],
    timing_info: Dict[str, Any],
    bitstream_path: Optional[Path],
    duration: float,
    stopped_at: str
):
    """Renders the comprehensive hardware resource utilization & timing Rich table."""
    console.print("\n")
    render_resource_table(f"Hardware Resource Utilization ({board_cfg['name']})", board_cfg, resources)

    f_target = timing_info.get("target_mhz", board_cfg.get("clk_freq", 27000000) / 1e6)
    clocks: List[Dict[str, Any]] = timing_info.get("clocks", [])
    if clocks:
        console.print()
        render_clock_table(clocks, f_target)
    elif timing_info.get("fmax_mhz"):
        f_max = timing_info["fmax_mhz"]
        render_clock_table([{"name": "sys_clk", "achieved": f_max, "constraint": f_target}], f_target)

    if bitstream_path and bitstream_path.exists():
        size_kib = bitstream_path.stat().st_size / 1024.0
        root = get_project_root()
        rel_bitstream = bitstream_path.relative_to(root) if bitstream_path.is_relative_to(root) else bitstream_path
        console.print(Panel(
            f"[bold cyan]Bitstream File :[/bold cyan] {rel_bitstream} ({size_kib:.1f} KiB)",
            title="[bold blue]Bitstream Summary[/bold blue]",
            border_style="blue",
            expand=False
        ))

    if stopped_at == "synth":
        console.print(f"[bold green][✓] Yosys synthesis completed in {duration:.1f}s. (Stopped at --synth-only / --yosys)[/bold green]\n")
    elif stopped_at == "pnr":
        console.print(f"[bold green][✓] Placement & Routing completed in {duration:.1f}s. (Stopped at --pnr-only / --nextpnr)[/bold green]\n")
    else:
        console.print(f"[bold green][✓] Synthesis, Placement & Routing completed in {duration:.1f}s. Ready to flash![/bold green]\n")

def _compile_scala_with_spinner(
    src_p: Path,
    rtl_dir: Path,
    project_root: Path,
    board: str,
    clk_override: Optional[str],
    baud_override: Optional[int],
    no_dsp: bool,
    rounding: Optional[str],
    engine: Optional[str],
    log_file: Any,
    hw_build_dir: Path,
    total_steps: int,
) -> bool:
    """Runs Scala -> Verilog compilation behind a Rich spinner, logging full Mill output to build.log."""
    import sys as _sys
    cmd = [_sys.executable]
    if not getattr(_sys, "frozen", False):
        cmd.append(str(project_root / "cli" / "main.py"))
    cmd.extend(["compile", str(src_p), "-o", str(rtl_dir), "--chain", "--soc", "--board", board])
    if clk_override:
        cmd.extend(["--clk", clk_override])
    if baud_override is not None:
        cmd.extend(["--baud", str(baud_override)])
    if no_dsp:
        cmd.append("--no-dsp")
    if rounding:
        cmd.extend(["--rounding", rounding])
    if engine:
        cmd.extend(["--engine", engine])

    log_file.write(f"--- Scala Compile Command ---\n{' '.join(cmd)}\n\n")
    log_file.flush()

    t0 = time.time()
    status = "Elaborating SpinalHDL model..."
    tail_lines: List[str] = []
    with Live(Spinner("dots", text=Text(f"[Step 1/{total_steps}] SpinalHDL -> Verilog : {status} (0.0s)", style="bold yellow")), console=console, refresh_per_second=10) as live:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            log_file.write(line)
            stripped = line.strip()
            if stripped:
                tail_lines.append(stripped)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)
            if "Elaborate components" in line:
                status = "Elaborating components..."
            elif "Checks and transforms" in line:
                status = "Checks and transforms..."
            elif "Generate Verilog" in line:
                status = "Generating Verilog RTL..."
            elif "compiling" in line.lower():
                status = "Compiling Scala sources..."
            elapsed = time.time() - t0
            live.update(Spinner("dots", text=Text(f"[Step 1/{total_steps}] SpinalHDL -> Verilog : {status} ({elapsed:.1f}s)", style="bold yellow")))
        proc.wait()

    duration = time.time() - t0
    if proc.returncode != 0:
        log_path = hw_build_dir / "build.log"
        console.print(f"[bold red]Scala compilation failed (exit {proc.returncode}). See {log_path} for details.[/bold red]")
        for tl in tail_lines[-10:]:
            console.print(f"  [dim]{tl}[/dim]")
        return False

    console.print(f" [bold green]✓[/bold green] [Step 1/{total_steps}] SpinalHDL -> Verilog completed in {duration:.1f}s.")
    return True


def _prepare_sources_and_constraints(
    src: Optional[Path],
    project_root: Path,
    hw_build_dir: Path,
    board: str,
    board_cfg: Dict[str, Any],
    clk_override: Optional[str],
    no_dsp: bool,
    rounding: Optional[str],
    top_name: Optional[str],
    cst_override: Optional[Path],
    log_file: Any,
    engine: Optional[str] = None,
    baud_override: Optional[int] = None,
) -> Tuple[Optional[List[Path]], Optional[str], Optional[Path], bool]:
    """Resolves source files, compiles .scala if needed, detects top module and adapts CST constraints."""
    if src is not None:
        src_p = src if src.is_absolute() else (project_root / src).resolve()
    else:
        rtl_cand = project_root / "rtl"
        verilog_cand = project_root / "verilog"
        if rtl_cand.exists() and list(rtl_cand.glob("*.v")):
            src_p = rtl_cand
        elif verilog_cand.exists() and list(verilog_cand.glob("*.v")):
            src_p = verilog_cand
        else:
            src_p = rtl_cand

    is_scala = src_p.is_file() and src_p.suffix == ".scala"
    if is_scala:
        in_clk_hz = board_cfg["clk_freq"]
        final_clk_hz = parse_frequency(clk_override) if clk_override else board_cfg.get("soc_clk_freq", in_clk_hz)
        final_clk_mhz = final_clk_hz / 1_000_000.0
        clk_label = (
            f"{final_clk_mhz:.2f} MHz (from {in_clk_hz / 1_000_000.0:.2f} MHz via PLL)"
            if final_clk_hz != in_clk_hz else f"{final_clk_mhz:.2f} MHz"
        )
        console.print(Panel(
            f"[bold]Target Board :[/bold] {board_cfg['name']} ({board_cfg['fpga']})\n"
            f"[bold]Source Model :[/bold] {src_p.relative_to(project_root) if src_p.is_relative_to(project_root) else src_p} (.scala)\n"
            f"[bold]Output Dir   :[/bold] {hw_build_dir.relative_to(project_root) if hw_build_dir.is_relative_to(project_root) else hw_build_dir}\n"
            f"[bold]Clock Target :[/bold] {clk_label}",
            title="[bold cyan]spinalML Hardware Builder[/bold cyan]",
            border_style="cyan"
        ))
        rtl_dir = project_root / "rtl"
        rtl_dir.mkdir(parents=True, exist_ok=True)
        for old_f in list(rtl_dir.glob("*.v")) + list(rtl_dir.glob("*.bin")):
            try:
                old_f.unlink()
            except Exception:
                pass
        ok = _compile_scala_with_spinner(
            src_p=src_p, rtl_dir=rtl_dir, project_root=project_root, board=board,
            clk_override=clk_override, baud_override=baud_override, no_dsp=no_dsp,
            rounding=rounding, engine=engine, log_file=log_file, hw_build_dir=hw_build_dir,
            total_steps=4,
        )
        if not ok:
            return None, None, None, True
        src_p = rtl_dir

    if src_p.is_dir():
        v_files = sorted(src_p.glob("*.v"))
    elif src_p.is_file() and src_p.suffix == ".v":
        v_files = [src_p]
    else:
        console.print(f"[bold red]Error: No Verilog files found at {src_p}[/bold red]")
        return None, None, None, is_scala

    if not v_files:
        console.print(f"[bold red]Error: No .v files found in directory {src_p}[/bold red]")
        return None, None, None, is_scala

    actual_top, ports = detect_top_module(v_files, top_name or board_cfg.get("build", {}).get("top_module"))

    if not is_scala:
        in_clk_hz = board_cfg["clk_freq"]
        final_clk_hz = parse_frequency(clk_override) if clk_override else board_cfg.get("soc_clk_freq", in_clk_hz)
        final_clk_mhz = final_clk_hz / 1_000_000.0
        clk_label = (
            f"{final_clk_mhz:.2f} MHz (from {in_clk_hz / 1_000_000.0:.2f} MHz via PLL)"
            if final_clk_hz != in_clk_hz else f"{final_clk_mhz:.2f} MHz"
        )
        console.print(Panel(
            f"[bold]Target Board :[/bold] {board_cfg['name']} ({board_cfg['fpga']})\n"
            f"[bold]Source RTL   :[/bold] {src_p.relative_to(project_root) if src_p.is_relative_to(project_root) else src_p} ({len(v_files)} Verilog file(s), top: [cyan]{actual_top}[/cyan])\n"
            f"[bold]Output Dir   :[/bold] {hw_build_dir.relative_to(project_root) if hw_build_dir.is_relative_to(project_root) else hw_build_dir}\n"
            f"[bold]Clock Target :[/bold] {clk_label}",
            title="[bold cyan]spinalML Hardware Builder[/bold cyan]",
            border_style="cyan"
        ))

    resolved_cst = resolve_constraints_file(board_cfg, cst_override)
    adapted_cst = hw_build_dir / "pins.cst"
    adapt_constraints_for_ports(resolved_cst, ports, adapted_cst)

    return v_files, actual_top, adapted_cst, is_scala


def _execute_yosys_synthesis(
    board_cfg: Dict[str, Any],
    actual_top: str,
    v_files: List[Path],
    hw_build_dir: Path,
    synth_json: Path,
    project_root: Path,
    eda_env: Dict[str, str],
    log_file: Any,
    no_dsp: bool,
    step_label: str = "1/3",
) -> Tuple[int, Dict[str, int], float]:
    """Runs Yosys synthesis and returns (returncode, resources, duration)."""
    yosys_bin = get_bin_path("yosys")
    synth_cmd_name = board_cfg.get("build", {}).get("synth_cmd", "synth_gowin")

    if no_dsp:
        if "-nodsp" not in synth_cmd_name:
            synth_cmd_name = f"{synth_cmd_name} -nodsp"

    selected_v_files = filter_unique_verilog_files(v_files, actual_top)
    v_args = " ".join([f'"{str(vf).replace(chr(92), "/")}"' for vf in selected_v_files])
    synth_json_posix = str(synth_json).replace(chr(92), "/")
    preserve_keep = bool(board_cfg.get("build", {}).get("preserve_keep_regs", False))
    if preserve_keep and "synth_gowin" in synth_cmd_name:
        m_fam = re.search(r'-family\s+(\S+)', synth_cmd_name)
        yosys_family = m_fam.group(1) if m_fam else (
            "gw2a" if str(board_cfg.get("family", "")).upper().startswith("GW2A") else "gw1n"
        )
        # Preserve (* keep = 1 *) registers across submodules before coarse optimization.
        yosys_script = (
            f"read_verilog -specify -DTIMING=1 -lib +/gowin/cells_sim.v; "
            f"read_verilog -specify -DTIMING=1 -lib +/gowin/cells_xtra_{yosys_family}.v; "
            f"read_verilog -sv {v_args}; "
            f"hierarchy -check -top {actual_top}; "
            f"proc; "
            f"setattr -set keep 1 */w:* */a:keep=1 %i %ci; "
            f'{synth_cmd_name} -top {actual_top} -run coarse: -json "{synth_json_posix}"'
        )
    else:
        yosys_script = f'read_verilog -sv {v_args}; {synth_cmd_name} -top {actual_top} -json "{synth_json_posix}"'

    yosys_args = [str(yosys_bin), "-p", yosys_script]
    log_file.write(f"Source Verilog files detected: {[f.name for f in v_files]}\n")
    log_file.write(f"Selected non-redundant files for Yosys: {[f.name for f in selected_v_files]}\n")
    log_file.write(f"\n--- Yosys Synthesis Command ---\n{' '.join(yosys_args)}\n\n")
    log_file.flush()

    pass_regex = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)*)\.\s+(Executing\s+.*)')
    lut_regex = re.compile(r'^\s*(?:LUT\d+|LUT)\s+(\d+)')
    dff_regex = re.compile(r'^\s*(?:DFF\w*|DFFE|DFFR)\s+(\d+)')

    resources: Dict[str, int] = {}
    t0 = time.time()
    current_status = "Elaborating RTL hierarchy..."

    with Live(Spinner("dots", text=Text(f"[Step {step_label}] Yosys : {current_status} (0.0s)", style="bold yellow")), console=console, refresh_per_second=10) as live:
        proc = subprocess.Popen(
            yosys_args,
            cwd=str(project_root),
            env=eda_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in proc.stdout:
            log_file.write(line)
            m_pass = pass_regex.search(line)
            if m_pass:
                pass_no = m_pass.group(1)
                pass_desc = m_pass.group(2).strip()
                current_status = f"Pass {pass_no} : {pass_desc}"

            m_lut = lut_regex.search(line)
            if m_lut:
                resources["LUT4"] = resources.get("LUT4", 0) + int(m_lut.group(1))
            m_dff = dff_regex.search(line)
            if m_dff:
                resources["FF"] = resources.get("FF", 0) + int(m_dff.group(1))

            elapsed = time.time() - t0
            live.update(Spinner("dots", text=Text(f"[Step {step_label}] Yosys Synthesis : {current_status} ({elapsed:.1f}s)", style="bold yellow")))

        proc.wait()

    duration_synth = time.time() - t0
    if proc.returncode != 0:
        log_path = hw_build_dir / "build.log"
        console.print(f"[bold red]Yosys synthesis failed with returncode {proc.returncode}. See {log_path} for details.[/bold red]")
        return proc.returncode, resources, duration_synth

    console.print(f" [bold green]✓[/bold green] [Step {step_label}] Yosys synthesis completed in {duration_synth:.1f}s.")
    resources = extract_yosys_resources(synth_json, actual_top)
    return 0, resources, duration_synth


def _prepare_sdc_constraints(default_sdc: Path, hw_build_dir: Path, in_clk_hz: int, soc_clk_hz: int) -> Path:
    """Renders an out-dir .sdc combining fixed board PLL clocks with sys_clk / host_clk from board JSON / --clk."""
    in_period_ns = 1000.0 / (in_clk_hz / 1_000_000.0)
    out_lines: List[str] = [
        f"create_clock -name sys_clk -period {in_period_ns:.3f} [get_nets ddr3.io_sys_clk]",
    ]
    if soc_clk_hz != in_clk_hz:
        soc_period_ns = 1000.0 / (soc_clk_hz / 1_000_000.0)
        out_lines.append(f"create_clock -name host_clk -period {soc_period_ns:.3f} [get_nets hostPll.io_clkout]")

    for line in default_sdc.read_text(encoding="utf-8").splitlines():
        if "create_clock" in line and ("-name sys_clk" in line or "-name host_clk" in line):
            continue
        out_lines.append(line)

    target_sdc = hw_build_dir / "constraints.sdc"
    target_sdc.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return target_sdc


_HEAP_ITER_RE = re.compile(r'at iteration #(\d+), type \w+:.*legal\s*=\s*(\d+)')
_SA_ITER_RE = re.compile(r'at iteration #(\d+):.*wirelen\s*=\s*(\d+)')
_ROUTER_ITER_RE = re.compile(r'iter=(\d+)\s+wires=(\d+)\s+overused=(\d+)')


def _update_pnr_progress(line: str, state: Dict[str, Any]) -> str:
    """Parses a nextpnr stdout line into a compact live status string."""
    status = state.get("status", "Packing logic clusters...")

    m_heap = _HEAP_ITER_RE.search(line)
    m_sa = _SA_ITER_RE.search(line)
    m_rt = _ROUTER_ITER_RE.search(line)

    if m_heap:
        status = f"Placing (HeAP #{m_heap.group(1)}, legal={m_heap.group(2)})"
    elif m_sa:
        status = f"Placing (SA #{m_sa.group(1)}, wirelen={m_sa.group(2)})"
    elif m_rt:
        overused = int(m_rt.group(3))
        best = min(state.get("best_overused", overused), overused)
        state["best_overused"] = best
        status = f"Routing (iter={m_rt.group(1)}, overused={overused}, best={best})"
    elif "Packing" in line:
        status = "Packing logic clusters..."
    elif "Placing" in line or "Running main analytical placer" in line:
        status = "Placing cells (HeAP)..."
    elif "Running simulated annealing" in line:
        status = "Refining placement (SA)..."
    elif "Running router" in line or "Routing" in line:
        status = "Routing nets..."
    elif "Timing" in line or "Max frequency for clock" in line:
        status = "Static timing analysis..."

    state["status"] = status
    return status


def _execute_nextpnr(
    board_cfg: Dict[str, Any],
    synth_json: Path,
    hw_build_dir: Path,
    adapted_cst: Path,
    final_clk_mhz: float,
    project_root: Path,
    eda_env: Dict[str, str],
    log_file: Any,
    step_label: str = "2/3",
) -> Tuple[int, Dict[str, int], Dict[str, Any], float]:
    """Runs nextpnr place & route and returns (returncode, resources, timing_info, duration)."""
    pnr_tool_name = board_cfg.get("build", {}).get("pnr_tool", "nextpnr-himbaechel")
    pnr_bin = get_bin_path(pnr_tool_name)
    pnr_json = hw_build_dir / "pnr.json"
    pnr_report_path = hw_build_dir / "pnr_report.json"

    extra_pnr_args = list(board_cfg.get("build", {}).get("pnr_args", []))
    default_sdc = board_cfg.get("build", {}).get("default_sdc")
    pnr_args = [
        str(pnr_bin),
        "--json", str(synth_json),
        "--write", str(pnr_json),
        "--report", str(pnr_report_path),
    ]
    sdc_path: Optional[Path] = None
    if default_sdc:
        cand = Path(default_sdc)
        sdc_path = cand if cand.is_absolute() else (project_root / cand)
    if sdc_path and sdc_path.exists() and "--sdc" not in extra_pnr_args:
        prepared_sdc = _prepare_sdc_constraints(
            sdc_path,
            hw_build_dir,
            int(board_cfg["clk_freq"]),
            int(round(final_clk_mhz * 1_000_000.0)),
        )
        pnr_args.extend(["--sdc", str(prepared_sdc)])
    else:
        pnr_args.extend(["--freq", str(final_clk_mhz)])
    pnr_args.extend(extra_pnr_args)

    if adapted_cst.exists() and "himbaechel" in pnr_tool_name:
        pnr_args.extend(["--vopt", f"cst={str(adapted_cst)}"])

    log_file.write(f"\n--- nextpnr Command ---\n{' '.join(pnr_args)}\n\n")
    log_file.flush()

    resources: Dict[str, int] = {}
    timing_info: Dict[str, Any] = {"target_mhz": final_clk_mhz}
    t1 = time.time()
    progress_state: Dict[str, Any] = {"status": "Packing logic clusters..."}
    pnr_status = progress_state["status"]

    with Live(Spinner("dots", text=Text(f"[Step {step_label}] nextpnr : {pnr_status} (0.0s)", style="bold yellow")), console=console, refresh_per_second=10) as live:
        proc = subprocess.Popen(
            pnr_args,
            cwd=str(project_root),
            env=eda_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        pnr_lut_regex = re.compile(r'^\s*Info:\s+LUT4:\s+(\d+)\s*/\s*(\d+)')
        pnr_alu_regex = re.compile(r'^\s*Info:\s+ALU:\s+(\d+)\s*/\s*(\d+)')
        pnr_lutram_regex = re.compile(
            r'^\s*Info:\s+(' + '|'.join(LUTRAM_SLOT_COSTS.keys()) + r'):\s+(\d+)\s*/\s*(\d+)'
        )
        pnr_dff_regex = re.compile(r'^\s*Info:\s+DFF[RE]*:\s+(\d+)\s*/\s*(\d+)')
        pnr_bsram_regex = re.compile(r'^\s*Info:\s+BSRAM:\s+(\d+)\s*/\s*(\d+)')
        pnr_dsp_regex = re.compile(r'^\s*Info:\s+MULT\w*:\s+(\d+)\s*/\s*(\d+)')
        fmax_regex = re.compile(r'Max frequency for clock.*:\s*([\d\.]+)\s*MHz')

        pnr_wide_mux_regex = re.compile(
            r'^\s*Info:\s+(' + '|'.join(sorted(WIDE_MUX_CELL_TYPES)) + r'):\s+(\d+)\s*/\s*(\d+)'
        )
        pnr_lutram_seen: Dict[str, int] = {}
        pnr_mux_seen: Dict[str, int] = {}
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            pnr_status = _update_pnr_progress(line, progress_state)

            m_lut = pnr_lut_regex.search(line)
            if m_lut:
                resources["LUT4"] = int(m_lut.group(1))
                resources["SLOTS_ARE_COMBINED"] = 1
                resources.pop("PURE_LUT", None)
            m_alu = pnr_alu_regex.search(line)
            if m_alu:
                resources["ALU"] = int(m_alu.group(1))
                resources["ALU_CAP"] = int(m_alu.group(2))
            m_mux = pnr_wide_mux_regex.search(line)
            if m_mux:
                pnr_mux_seen[m_mux.group(1)] = int(m_mux.group(2))
                resources["WIDE_MUX"] = sum(pnr_mux_seen.values())
            m_ram = pnr_lutram_regex.search(line)
            if m_ram:
                ram_type, used_s, cap_s = m_ram.group(1), int(m_ram.group(2)), int(m_ram.group(3))
                pnr_lutram_seen[ram_type] = used_s
                resources["LUTRAM"] = sum(pnr_lutram_seen.values())
                resources["LUTRAM_SLOTS"] = sum(u * LUTRAM_SLOT_COSTS[t] for t, u in pnr_lutram_seen.items())
                resources["LUTRAM_CAP"] = max(resources.get("LUTRAM_CAP", 0), cap_s)
            m_dff = pnr_dff_regex.search(line)
            if m_dff:
                resources["FF"] = int(m_dff.group(1))
            m_bsram = pnr_bsram_regex.search(line)
            if m_bsram:
                resources["BRAM"] = int(m_bsram.group(1))
            m_dsp = pnr_dsp_regex.search(line)
            if m_dsp:
                resources["DSP"] = int(m_dsp.group(1))

            m_fmax = fmax_regex.search(line)
            if m_fmax:
                timing_info["fmax_mhz"] = float(m_fmax.group(1))

            elapsed = time.time() - t1
            live.update(Spinner("dots", text=Text(f"[Step {step_label}] nextpnr : {pnr_status} ({elapsed:.1f}s)", style="bold yellow")))

        proc.wait()

    duration_pnr = time.time() - t1
    if proc.returncode != 0:
        log_path = hw_build_dir / "build.log"
        console.print(f"[bold red]nextpnr failed with returncode {proc.returncode}. See {log_path} for details.[/bold red]")
        return proc.returncode, resources, timing_info, duration_pnr

    pnr_res, fmax_achieved, clocks = extract_pnr_resources(pnr_report_path)
    if pnr_res:
        resources.update(pnr_res)
    if fmax_achieved is not None:
        timing_info["fmax_mhz"] = fmax_achieved
    if clocks:
        timing_info["clocks"] = clocks

    console.print(f" [bold green]✓[/bold green] [Step {step_label}] nextpnr Place & Route completed in {duration_pnr:.1f}s.")
    return 0, resources, timing_info, duration_pnr


def _execute_bitstream_packing(
    board_cfg: Dict[str, Any],
    pnr_json: Path,
    hw_build_dir: Path,
    project_root: Path,
    eda_env: Dict[str, str],
    log_file: Any,
    step_label: str = "3/3",
) -> Tuple[int, Optional[Path], float]:
    """Packs bitstream using board pack tool and returns (returncode, bitstream_path, duration)."""
    pack_tool_name = board_cfg.get("build", {}).get("pack_tool", "gowin_pack")
    if pack_tool_name == "gowin_pack":
        apply_toolchain_patches(pnr_json, console=console)

    pack_bin = get_bin_path(pack_tool_name)
    bitstream_name = board_cfg.get("build", {}).get("bitstream_name", "top.fs")
    bitstream_path = hw_build_dir / bitstream_name

    pack_args = [str(pack_bin)]
    pack_args.extend(board_cfg.get("build", {}).get("pack_args", []))
    pack_args.extend(["-o", str(bitstream_path), str(pnr_json)])

    log_file.write(f"\n--- Bitstream Pack Command ---\n{' '.join(pack_args)}\n\n")
    log_file.flush()

    t2 = time.time()
    with Live(Spinner("dots", text=Text(f"[Step {step_label}] Bitstream packaging into {bitstream_name}... (0.0s)", style="bold yellow")), console=console, refresh_per_second=10) as live:
        proc = subprocess.Popen(
            pack_args,
            cwd=str(project_root),
            env=eda_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        for line in proc.stdout:
            log_file.write(line)
            elapsed = time.time() - t2
            live.update(Spinner("dots", text=Text(f"[Step {step_label}] Bitstream packaging into {bitstream_name}... ({elapsed:.1f}s)", style="bold yellow")))
        proc.wait()

    duration_pack = time.time() - t2
    if proc.returncode != 0:
        log_path = hw_build_dir / "build.log"
        console.print(f"[bold red]Bitstream packing failed with returncode {proc.returncode}. See {log_path} for details.[/bold red]")
        return proc.returncode, None, duration_pack

    console.print(f" [bold green]✓[/bold green] [Step {step_label}] Bitstream {bitstream_name} packaged successfully in {duration_pack:.1f}s.")
    return 0, bitstream_path, duration_pack


def run_build(
    src: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    board: str = DEFAULT_BOARD,
    cst_override: Optional[Path] = None,
    top_name: Optional[str] = None,
    synth_only: bool = False,
    pnr_only: bool = False,
    clk_override: Optional[str] = None,
    no_dsp: bool = False,
    rounding: Optional[str] = None,
    engine: Optional[str] = None,
    baud_override: Optional[int] = None,
    ignore_limits: bool = False,
    skip_yosys: bool = False,
) -> int:
    """
    Orchestrates the entire hardware build pipeline:
    1. Optional compilation of .scala model -> Verilog
    2. Yosys RTL Elaboration & Technology Mapping (skipped with skip_yosys=True)
    3. nextpnr Placement & Routing
    4. Bitstream Packaging (gowin_pack)
    """
    project_root = get_project_root()
    start_total_time = time.time()

    if skip_yosys and synth_only:
        console.print("[bold red]Error: --skip-yosys cannot be combined with --synth-only.[/bold red]")
        return 1

    # 1. Load board configuration
    try:
        board_cfg = load_board_config(board)
    except Exception as e:
        console.print(f"[bold red]Error loading board profile '{board}': {e}[/bold red]")
        return 1

    # 2. Resolve clock frequency & output directories
    final_clk_hz = parse_frequency(clk_override) if clk_override else board_cfg.get("soc_clk_freq", board_cfg["clk_freq"])
    final_clk_mhz = final_clk_hz / 1_000_000.0

    board_slug = board_cfg["file_path"].stem
    if out_dir:
        hw_build_dir = out_dir if out_dir.is_absolute() else (project_root / out_dir).resolve()
    else:
        hw_build_dir = project_root / "hw_build" / board_slug
    hw_build_dir.mkdir(parents=True, exist_ok=True)

    synth_json = hw_build_dir / "synth.json"
    eda_env = get_eda_env()
    timing_info: Dict[str, Any] = {"target_mhz": final_clk_mhz}
    resources: Dict[str, int] = {}

    if skip_yosys:
        if not synth_json.exists():
            console.print(f"[bold red]Error: --skip-yosys requires an existing netlist at {synth_json}.[/bold red]")
            return 1
        if src and src.exists() and src.is_file() and src.stat().st_mtime > synth_json.stat().st_mtime:
            console.print(f"[bold yellow]Warning:[/bold yellow] {src} is newer than {synth_json}; reusing existing synthesis anyway.")
        actual_top = top_name or board_cfg.get("build", {}).get("top_module", "top")
        if cst_override and cst_override.exists():
            adapted_cst = cst_override
        elif (hw_build_dir / "pins.cst").exists():
            adapted_cst = hw_build_dir / "pins.cst"
        else:
            default_cst = board_cfg.get("build", {}).get("default_cst")
            if default_cst:
                cand_cst = Path(default_cst)
                adapted_cst = cand_cst if cand_cst.is_absolute() else (project_root / cand_cst)
            else:
                adapted_cst = hw_build_dir / "pins.cst"
        step_pnr = "1/1" if pnr_only else "1/2"
        step_pack = "2/2"
        console.print(f"[bold cyan]Reusing existing synthesis:[/bold cyan] {synth_json} (skipping Scala & Yosys)")
        log_path = hw_build_dir / "build.log"
        log_file = open(log_path, "w", encoding="utf-8")
    else:
        log_path = hw_build_dir / "build.log"
        log_file = open(log_path, "w", encoding="utf-8")

        # 3. Source & constraint preparation
        v_files, actual_top, adapted_cst, is_scala = _prepare_sources_and_constraints(
            src=src,
            project_root=project_root,
            hw_build_dir=hw_build_dir,
            board=board,
            board_cfg=board_cfg,
            clk_override=clk_override,
            no_dsp=no_dsp,
            rounding=rounding,
            top_name=top_name,
            cst_override=cst_override,
            log_file=log_file,
            engine=engine,
            baud_override=baud_override,
        )
        if v_files is None or actual_top is None or adapted_cst is None:
            log_file.close()
            return 1

        total_steps = 4 if is_scala else 3
        step_synth = f"{2 if is_scala else 1}/{total_steps}"
        step_pnr   = f"{3 if is_scala else 2}/{total_steps}"
        step_pack  = f"{4 if is_scala else 3}/{total_steps}"

        # 4. Yosys Synthesis
        rc_synth, resources, duration_synth = _execute_yosys_synthesis(
            board_cfg=board_cfg,
            actual_top=actual_top,
            v_files=v_files,
            hw_build_dir=hw_build_dir,
            synth_json=synth_json,
            project_root=project_root,
            eda_env=eda_env,
            log_file=log_file,
            no_dsp=no_dsp,
            step_label=step_synth,
        )
        if rc_synth != 0:
            log_file.close()
            return rc_synth

        if synth_only:
            log_file.close()
            render_final_report(board_cfg, actual_top, resources, timing_info, None, duration_synth, stopped_at="synth")
            return 0

        # Intermediate Yosys summary & fail-fast check on hard resources (BSRAM / DSP)
        console.print()
        render_resource_table(f"Yosys Synthesis Estimate ({board_cfg['name']})", board_cfg, resources)
        if not check_synth_limits(board_cfg, resources, ignore_limits=ignore_limits):
            log_file.close()
            return 1
        console.print()

    # 5. nextpnr Place & Route
    rc_pnr, pnr_res, pnr_timing, duration_pnr = _execute_nextpnr(
        board_cfg=board_cfg,
        synth_json=synth_json,
        hw_build_dir=hw_build_dir,
        adapted_cst=adapted_cst,
        final_clk_mhz=final_clk_mhz,
        project_root=project_root,
        eda_env=eda_env,
        log_file=log_file,
        step_label=step_pnr,
    )
    if rc_pnr != 0:
        log_file.close()
        return rc_pnr

    resources.update(pnr_res)
    timing_info.update(pnr_timing)

    if pnr_only:
        log_file.close()
        total_d = time.time() - start_total_time
        render_final_report(board_cfg, actual_top, resources, timing_info, None, total_d, stopped_at="pnr")
        return 0

    # 6. Bitstream Packaging
    pnr_json = hw_build_dir / "pnr.json"
    rc_pack, bitstream_path, _ = _execute_bitstream_packing(
        board_cfg=board_cfg,
        pnr_json=pnr_json,
        hw_build_dir=hw_build_dir,
        project_root=project_root,
        eda_env=eda_env,
        log_file=log_file,
        step_label=step_pack,
    )
    log_file.close()

    if rc_pack != 0:
        return rc_pack

    total_duration = time.time() - start_total_time
    render_final_report(board_cfg, actual_top, resources, timing_info, bitstream_path, total_duration, stopped_at="full")
    return 0
