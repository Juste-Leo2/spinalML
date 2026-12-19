# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Runner for `spinalML import <model.onnx>` delegating ONNX parsing to the managed venv."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console

from ..config import CLI_DIR, get_active_framework_root
from .cocotb import find_python_interpreter


console = Console(legacy_windows=False)


def preflight_onnx_interpreter(py_bin: str) -> Optional[str]:
    """Verify the managed Python env has `onnx` installed."""
    code = "import importlib.util; print(importlib.util.find_spec('onnx') is not None)"
    try:
        res = subprocess.run([py_bin, "-c", code], capture_output=True, text=True, timeout=30)
    except Exception as exc:
        return f"Failed to inspect {py_bin}: {exc}"
    if res.returncode != 0:
        return f"{py_bin} check failed: {(res.stderr or '').strip()[-300:]}"
    if res.stdout.strip() != "True":
        return (
            f"{py_bin} is missing 'onnx'. "
            "Install ONNX deps with: "
            f"uv pip install --python \"{py_bin}\" -r requirements/onnx.txt"
        )
    return None


def _subprocess_env() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    cli_path = str(CLI_DIR.resolve())
    env["PYTHONPATH"] = os.pathsep.join([cli_path, existing]) if existing else cli_path
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_onnx_import(
    model_path: Optional[Path] = None,
    check_only: bool = True,
    out_dir: Optional[Path] = None,
    engine: str = "folded",
    as_json: bool = False,
    catalog: bool = False,
    no_shape_inference: bool = False,
) -> int:
    """Validate an ONNX model (or dump the ONNX catalog) using the managed Python env."""
    py_bin = find_python_interpreter()
    if not py_bin:
        console.print("[bold red]Error:[/] Managed Python venv not found. Run 'spinalml setup' first.")
        return 1

    err = preflight_onnx_interpreter(py_bin)
    if err:
        console.print(f"[bold red]Error:[/] {err}")
        return 1

    if catalog:
        script = (
            "import json; "
            "from spinalml_cli.onnx_bridge.parser import get_onnx_catalog; "
            "from spinalml_cli.onnx_bridge.ops import compute_catalog_coverage, lookup_op; "
            "cat = get_onnx_catalog(); "
            "cov = compute_catalog_coverage(cat); "
            "rows = [{'domain': d, 'op': n, 'status': lookup_op(n, d).status.value, "
            "'target': lookup_op(n, d).spinal_target} for d, n in cat]; "
            "print(json.dumps({'coverage': cov, 'ops': rows}))"
        )
        res = subprocess.run([py_bin, "-c", script], env=_subprocess_env(), capture_output=True, text=True)
        if res.returncode != 0:
            console.print(f"[bold red]Error:[/] {(res.stderr or res.stdout).strip()}")
            return res.returncode
        payload = json.loads(res.stdout)
        if as_json:
            print(json.dumps(payload, indent=2))
            return 0
        cov = payload["coverage"]
        console.print(
            f"[bold cyan]ONNX Catalog Coverage[/] ({cov['catalog_total']} schemas): "
            f"direct={cov['direct']}, folded={cov['folded']}, decomposed={cov['decomposed']}, "
            f"ops_only={cov['ops_only']}, unsupported={cov['unsupported']}"
        )
        for status_filter in ("direct", "folded", "decomposed", "ops_only"):
            names = [r["op"] if r["domain"] == "ai.onnx" else f"{r['domain']}:{r['op']}"
                     for r in payload["ops"] if r["status"] == status_filter]
            if names:
                console.print(f"  [bold]{status_filter.upper():<11}[/] ({len(names):>2}): {', '.join(names)}")
        return 0

    if model_path is None:
        console.print("[bold red]Error:[/] Missing model.onnx path (or pass --catalog).")
        return 1

    resolved_model = model_path if model_path.is_absolute() else (Path.cwd() / model_path).resolve()
    if not resolved_model.exists():
        console.print(f"[bold red]Error:[/] ONNX file not found: {resolved_model}")
        return 1

    ir_out: Optional[Path] = None
    if out_dir is not None:
        resolved_out = out_dir if out_dir.is_absolute() else (Path.cwd() / out_dir).resolve()
        ir_out = resolved_out / f"{resolved_model.stem}.ir.json"

    req = {
        "model": str(resolved_model),
        "engine": engine,
        "ir_out": str(ir_out) if ir_out else "",
        "shape_inference": not no_shape_inference,
    }
    script = (
        "import json, sys; from pathlib import Path; "
        "from spinalml_cli.onnx_bridge.parser import parse_onnx_file; "
        "from spinalml_cli.onnx_bridge.checker import check_graph, format_report_text; "
        "req = json.loads(sys.argv[1]); "
        "g = parse_onnx_file(Path(req['model']), run_shape_inference=req['shape_inference']); "
        "if req['ir_out']: g.save_json(Path(req['ir_out'])); "
        "rep = check_graph(g, engine=req['engine']); "
        "print(json.dumps({'ok': rep.ok, 'report': rep.to_dict(), 'text': format_report_text(rep)}))"
    )
    res = subprocess.run(
        [py_bin, "-c", script, json.dumps(req)],
        cwd=str(get_active_framework_root()),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        console.print(f"[bold red]Error:[/] {(res.stderr or res.stdout).strip()}")
        return res.returncode

    payload = json.loads(res.stdout)
    if as_json:
        print(json.dumps(payload["report"], indent=2))
    else:
        print(payload["text"])
        if ir_out:
            print(f"IR written : {ir_out}")
        if not check_only:
            print("Note       : Scala/DagGraph codegen is step 2; run with --check or -o <dir> for IR export.")
    return 0 if payload["ok"] else 1
