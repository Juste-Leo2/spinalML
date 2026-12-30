# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Runner for `spinalML import <model.onnx>` delegating ONNX parsing/codegen to the managed venv."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console

from ..board import load_board_config
from ..config import CLI_DIR, DEFAULT_DDR_BOARD, get_active_framework_root, get_bin_path
from ..pyenv import ensure_package_group
from .env import setup_tool_env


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
        return f"{py_bin} is missing 'onnx'. Run 'spinalml setup' first."
    return None


def _subprocess_env() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    cli_path = str(CLI_DIR.resolve())
    env["PYTHONPATH"] = os.pathsep.join([cli_path, existing]) if existing else cli_path
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _resolve_pack_baudrate(board: str, baud: Optional[int]) -> Optional[int]:
    """Resolves the UART baudrate for config.json export from CLI --baud or board profile."""
    try:
        final_baud = int(baud) if baud is not None else int(load_board_config(board).get("baud_rate", 115200))
    except Exception as exc:
        console.print(f"[bold red]Error resolving board '{board}' baudrate:[/] {exc}")
        return None
    if final_baud <= 0:
        console.print(f"[bold red]Error:[/] --baud must be positive (got {final_baud}).")
        return None
    return final_baud


def _pack_bundle_via_scala(
    out_dir: Path,
    model_name: str,
    package_name: str,
    params_json: Path,
    board: str,
    baud: Optional[int] = None,
) -> int:
    """Invoke Scala `FoldedParamsLoader` + `RuntimeArtifact.exportFoldedBundle` via `mill -j 1`."""
    baudrate = _resolve_pack_baudrate(board, baud)
    if baudrate is None:
        return 1
    project_root = get_active_framework_root()
    mill_bin = get_bin_path("mill")
    if not mill_bin.exists():
        console.print(f"[bold red]Error:[/] Mill executable not found at {mill_bin}. Run 'spinalml setup' first.")
        return 1

    model_scala = out_dir / "Model.scala"
    if not model_scala.exists():
        console.print(f"[bold red]Error:[/] Missing {model_scala} for --pack.")
        return 1

    auto_dir = project_root / "spinalML" / "src" / "spinalml_auto"
    auto_dir.mkdir(parents=True, exist_ok=True)
    tmp_model = auto_dir / "ImportedModel.scala"
    tmp_runner = auto_dir / "BundleExportRunner.scala"

    out_esc = str(out_dir.resolve()).replace("\\", "/")
    params_esc = str(params_json.resolve()).replace("\\", "/")
    runner_code = f"""package spinalml_auto

import java.nio.file.Paths
import {package_name}.Model
import spinal.core._
import spinalML.nn.FoldedParamsLoader

object BundleExportRunner {{
  def main(args: Array[String]): Unit = {{
    var cfgPath: java.nio.file.Path = null
    SpinalConfig().generateVerilog {{
      val acc = new Model()
      cfgPath = FoldedParamsLoader.exportBundleFromFile(
        outDir = Paths.get("{out_esc}"),
        modelName = "{model_name}",
        acc = acc,
        paramsJsonPath = Paths.get("{params_esc}"),
        target = "{board}",
        uartBaudrate = {baudrate}
      )
      acc
    }}
    println(s"[ONNX-PACK] Wrote bundle: $cfgPath")
  }}
}}
"""
    try:
        shutil.copy2(model_scala, tmp_model)
        tmp_runner.write_text(runner_code, encoding="utf-8")
        console.print("[bold cyan]Packing weights.bin + config.json via Scala FoldedWeightPacker...[/]")
        cmd = [
            str(mill_bin),
            "-j", "1",
            "--no-server",
            "--disable-ticker",
            "spinalML.runMain",
            "spinalml_auto.BundleExportRunner",
        ]
        res = subprocess.run(cmd, cwd=str(project_root), env=setup_tool_env(), capture_output=True, text=True)
        if res.returncode != 0:
            tail = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()[-30:]
            console.print("[bold red]Error:[/] Scala bundle export failed:")
            for line in tail:
                console.print(line)
            return res.returncode
        return 0
    finally:
        for f in (tmp_model, tmp_runner):
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
        try:
            if auto_dir.exists() and not any(auto_dir.iterdir()):
                auto_dir.rmdir()
        except OSError:
            pass


def run_onnx_import(
    model_path: Optional[Path] = None,
    check_only: bool = True,
    out_dir: Optional[Path] = None,
    engine: str = "folded",
    dtype: str = "I8",
    package_name: str = "imported",
    input_scale: float = 1.0 / 32.0,
    calib_path: Optional[Path] = None,
    dump_weights: bool = False,
    pack: bool = False,
    board: str = DEFAULT_DDR_BOARD,
    baud: Optional[int] = None,
    as_json: bool = False,
    catalog: bool = False,
    no_shape_inference: bool = False,
) -> int:
    """Validate an ONNX model, generate IR/Model.scala/params (+ optional weights.bin), or dump the catalog."""
    try:
        py_bin = ensure_package_group("base", console=console)
        if calib_path is not None:
            py_bin = ensure_package_group("calib", console=console)
    except Exception as exc:
        console.print(f"[bold red]Error preparing Python environment for import:[/] {exc}")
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

    resolved_out: Optional[Path] = None
    if out_dir is not None:
        resolved_out = out_dir if out_dir.is_absolute() else (Path.cwd() / out_dir).resolve()

    resolved_calib: Optional[Path] = None
    if calib_path is not None:
        resolved_calib = calib_path if calib_path.is_absolute() else (Path.cwd() / calib_path).resolve()
        if not resolved_calib.exists():
            console.print(f"[bold red]Error:[/] Calibration file not found: {resolved_calib}")
            return 1

    req = {
        "model": str(resolved_model),
        "engine": engine,
        "dtype": dtype,
        "package_name": package_name,
        "input_scale": float(input_scale),
        "calib_path": str(resolved_calib) if resolved_calib else "",
        "dump_weights": bool(dump_weights),
        "out_dir": str(resolved_out) if resolved_out else "",
        "codegen": (resolved_out is not None) and (not check_only),
        "shape_inference": not no_shape_inference,
        "stem": resolved_model.stem,
    }
    script = r"""
import json, sys
from pathlib import Path
import numpy as np
from spinalml_cli.onnx_bridge.parser import parse_onnx_file, extract_onnx_weights
from spinalml_cli.onnx_bridge.canonicalize import canonicalize_graph
from spinalml_cli.onnx_bridge.checker import check_graph, format_report_text
from spinalml_cli.onnx_bridge.codegen import generate_model_scala
from spinalml_cli.onnx_bridge.quantize import calibrate_onnx_activations, quantize_layers_i8, write_folded_params_raw

req = json.loads(sys.argv[1])
model_p = Path(req["model"])
g = parse_onnx_file(model_p, run_shape_inference=req["shape_inference"])
weights = extract_onnx_weights(model_p)
canon = canonicalize_graph(g, weights=weights)
rep = check_graph(g, engine=req["engine"])
artifacts = {}
codegen_warnings = list(canon.warnings)

if req["out_dir"]:
    out_d = Path(req["out_dir"])
    out_d.mkdir(parents=True, exist_ok=True)
    ir_path = out_d / f"{req['stem']}.ir.json"
    g.save_json(ir_path)
    artifacts["ir"] = str(ir_path)

    if req["codegen"] and rep.ok:
        eng_arg = "dataflow" if req["engine"].lower().startswith("dataflow") else "folded-compact"
        cg = generate_model_scala(
            g,
            weights=weights,
            package_name=req["package_name"],
            class_name="Model",
            dtype=req["dtype"],
            engine=eng_arg,
        )
        scala_path = out_d / "Model.scala"
        scala_path.write_text(cg.scala_code, encoding="utf-8")
        artifacts["scala"] = str(scala_path)
        codegen_warnings.extend(cg.warnings)

        if cg.layer_weights:
            eff_in_scale = req["input_scale"]
            calib_out_scales = None
            if req["calib_path"]:
                eff_in_scale, calib_out_scales = calibrate_onnx_activations(
                    model_path=model_p,
                    samples_path=Path(req["calib_path"]),
                    layer_output_tensors=cg.layer_output_tensors,
                )
            q_layers = quantize_layers_i8(
                cg.layer_weights,
                input_scale=eff_in_scale,
                output_scales=calib_out_scales,
                layer_parents=cg.layer_parents,
                layer_qparams=cg.layer_qparams,
            )
            last_out_scale = q_layers[max(q_layers.keys())].out_scale
            p_json, p_raw = write_folded_params_raw(
                out_dir=out_d,
                stem=req["stem"],
                input_shape=cg.input_shape,
                output_shape=cg.output_shape,
                quantized=q_layers,
                input_scale=eff_in_scale,
                output_scale=last_out_scale,
            )
            artifacts["params"] = str(p_json)
            artifacts["weights_raw"] = str(p_raw)

            if req["dump_weights"]:
                npz_dict = {}
                for lidx, entry in cg.layer_weights.items():
                    npz_dict[f"layer_{lidx}_w"] = entry["w"]
                    if "b" in entry:
                        npz_dict[f"layer_{lidx}_b"] = entry["b"]
                w_path = out_d / f"{req['stem']}.weights.npz"
                np.savez(w_path, **npz_dict)
                artifacts["weights_npz"] = str(w_path)

print(json.dumps({
    "ok": rep.ok,
    "report": rep.to_dict(),
    "text": format_report_text(rep),
    "canonicalized": canon.applied,
    "artifacts": artifacts,
    "codegen_warnings": codegen_warnings,
}))
"""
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
    artifacts = payload.get("artifacts", {})

    if payload["ok"] and pack and not check_only:
        if resolved_out is None or "params" not in artifacts:
            console.print("[bold red]Error:[/] --pack requires -o <out_dir> and at least one quantized Conv/Linear layer.")
            return 1
        rc_pack = _pack_bundle_via_scala(
            out_dir=resolved_out,
            model_name=resolved_model.stem,
            package_name=package_name,
            params_json=Path(artifacts["params"]),
            board=board,
            baud=baud,
        )
        if rc_pack != 0:
            return rc_pack
        artifacts["config"] = str(resolved_out / "config.json")
        artifacts["weights_bin"] = str(resolved_out / "weights.bin")

    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["text"])
        if payload.get("canonicalized"):
            print("Canonicalized:")
            for msg in payload["canonicalized"]:
                print(f"  [PASS] {msg}")
        for w in payload.get("codegen_warnings", []):
            print(f"  [WARN] {w}")
        for k, v in artifacts.items():
            print(f"{k.upper():<12}: {v}")
    return 0 if payload["ok"] else 1
