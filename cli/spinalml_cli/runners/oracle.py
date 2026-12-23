# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Two-pass PyTorch CPU oracle runner (mill -j 1 RTL trace export -> pytest)."""

import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.panel import Panel

from ..config import get_active_framework_root, get_bin_path
from ..pyenv import ensure_package_group, find_python_interpreter
from .env import setup_tool_env


console = Console(force_terminal=True)


def preflight_oracle_interpreter(py_bin: str) -> Optional[str]:
    """Verify the managed Python env has pytest, numpy, and torch CPU."""
    code = (
        "import importlib.util; "
        "mods=['pytest','numpy','torch']; "
        "missing=[m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(','.join(missing))"
    )
    try:
        res = subprocess.run([py_bin, "-c", code], capture_output=True, text=True, timeout=30)
    except Exception as e:
        return f"Failed to inspect {py_bin}: {e}"
    if res.returncode != 0:
        return f"{py_bin} check failed: {(res.stderr or '').strip()[-300:]}"
    missing = res.stdout.strip()
    if missing:
        return (
            f"{py_bin} is missing: {missing}. "
            "Run 'spinalml setup' or check your network connection."
        )
    return None


def _run_scala_oracle(
    project_root: Path,
    out_dir: Path,
    seed: int,
    filter_pattern: Optional[str],
    verbose: bool,
    log_dir: Path,
) -> int:
    mill_bin = get_bin_path("mill")
    if not mill_bin.exists():
        console.print(f"[bold red]Error:[/] Mill executable not found at {mill_bin}. Run 'spinalml setup' first.")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.json"):
        try:
            stale.unlink()
        except OSError:
            pass

    cmd: List[str] = [
        str(mill_bin),
        "-j", "1",
        "--no-server",
        "--disable-ticker",
        "spinalML.test.runMain",
        "spinalML.oracle.OracleRunner",
        "--out", str(out_dir),
        "--seed", str(seed),
    ]
    if filter_pattern:
        cmd.extend(["--filter", filter_pattern])

    env = setup_tool_env()
    console.print(f"[bold cyan][1/2] Generating RTL simulation traces[/] (seed={seed}, out={out_dir})...")
    t0 = time.monotonic()

    res = subprocess.run(cmd, cwd=str(project_root), env=env) if verbose else subprocess.run(
        cmd, cwd=str(project_root), env=env, capture_output=True, text=True
    )
    dt = time.monotonic() - t0
    if not verbose:
        log_file = log_dir / "oracle_sim.log"
        log_file.write_text((res.stdout or "") + "\n" + (res.stderr or ""), encoding="utf-8", errors="replace")

    for build_dir in (out_dir / "sim", out_dir / "rtl", project_root / "out" / "oracle" / "sim", project_root / "out" / "oracle" / "rtl"):
        if build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)

    if res.returncode != 0:
        if verbose:
            console.print(f"[bold red]RTL trace generation failed[/] (rc={res.returncode}) in {dt:.1f}s")
        else:
            console.print(f"[bold red]RTL trace generation failed[/] (rc={res.returncode}) in {dt:.1f}s -> {log_file}")
            tail = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()[-25:]
            for line in tail:
                console.print(line)
        return res.returncode

    console.print(f"[green]RTL traces generated[/] in {dt:.1f}s")
    return 0


def run_all_oracle_tests(
    filter_pattern: Optional[str] = None,
    seed: int = 42,
    skip_sim: bool = False,
    strict: bool = False,
    fail_fast: bool = False,
    verbose: bool = False,
    log_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    extra_args: Optional[List[str]] = None,
) -> int:
    project_root = get_active_framework_root()
    tests_dir = project_root / "tests" / "oracle"
    if not tests_dir.exists():
        console.print(f"[bold red]Error:[/] Oracle test directory not found: {tests_dir}")
        return 1

    resolved_out = out_dir if out_dir is not None else (project_root / "out" / "oracle")
    resolved_log = log_dir if log_dir is not None else (project_root / "out" / "oracle_reports")
    resolved_log.mkdir(parents=True, exist_ok=True)

    console.print(Panel(
        "[bold cyan]SpinalML PyTorch CPU Oracle Suite Runner[/]\n"
        f"Mode: [bold]2-pass (mill -j 1 -> PyTorch CPU pytest)[/] | seed={seed} | strict={strict}",
        border_style="cyan",
        expand=False,
    ))

    # Ensure Python oracle deps (pytest, numpy, torch CPU) BEFORE running mill.
    try:
        ensure_package_group("base", console=console)
        py_bin = ensure_package_group("oracle", console=console)
    except Exception as exc:
        console.print(f"[bold red]Error preparing oracle Python environment:[/] {exc}")
        return 1

    if not skip_sim:
        rc = _run_scala_oracle(project_root, resolved_out, seed, filter_pattern, verbose, resolved_log)
        if rc != 0:
            return rc
    else:
        console.print(f"[yellow][1/2] Skipping RTL simulation (--skip-sim); reusing traces in {resolved_out}[/]")

    traces = sorted(resolved_out.glob("*.json"))
    if not traces:
        console.print(f"[bold red]Error:[/] No oracle trace JSON files found in {resolved_out}")
        return 1

    py_bin = find_python_interpreter() or py_bin
    if not py_bin:
        console.print("[bold red]Error:[/] Managed Python venv not found. Run 'spinalml setup' first.")
        return 1

    preflight_err = preflight_oracle_interpreter(py_bin)
    if preflight_err:
        console.print(f"[bold red]Error:[/] {preflight_err}")
        return 1

    console.print(f"[bold cyan][2/2] Comparing {len(traces)} RTL trace(s) against PyTorch CPU[/]...")
    cmd: List[str] = [py_bin, "-m", "pytest", str(tests_dir)]
    if filter_pattern:
        pytest_expr = " or ".join(t.strip() for t in filter_pattern.split(",") if t.strip())
        if pytest_expr:
            cmd.extend(["-k", pytest_expr])
    if strict:
        cmd.append("--strict-oracle")
    if fail_fast:
        cmd.append("-x")
    if verbose:
        cmd.extend(["-v", "-s"])
    if extra_args:
        cmd.extend(extra_args)

    env = setup_tool_env()
    env["SPINALML_ORACLE_DIR"] = str(resolved_out.resolve())
    env["SPINALML_ORACLE_REPORTS_DIR"] = str(resolved_log.resolve())
    env["SPINALML_ORACLE_STRICT"] = "1" if strict else "0"
    env["PYTHONUNBUFFERED"] = "1"

    res = subprocess.run(cmd, cwd=str(project_root), env=env)
    metrics_log = resolved_log / "oracle_metrics.log"
    if metrics_log.exists():
        console.print(f"[cyan]Metrics report:[/] {metrics_log}")
    return res.returncode
