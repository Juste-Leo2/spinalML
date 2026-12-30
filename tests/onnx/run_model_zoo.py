#!/usr/bin/env python3
# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Optional real-world ONNX model zoo downloader and compatibility probe.

Not executed by default pytest runs. Downloads models listed in `model_zoo.json`
into `tests/onnx/.cache/` (git-ignored), verifies SHA-256 checksums, and runs
parse -> canonicalize -> check_graph (plus codegen when compatible).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
CLI_DIR = HERE.parents[1] / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from spinalml_cli.onnx_bridge import canonicalize_graph, check_graph, generate_model_scala  # noqa: E402
from spinalml_cli.onnx_bridge.parser import extract_onnx_weights, parse_onnx_file  # noqa: E402

MANIFEST_PATH = HERE / "model_zoo.json"
CACHE_DIR = HERE / ".cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_model(entry: Dict[str, object], cache_dir: Path) -> Path:
    name = str(entry["name"])
    url = str(entry["url"])
    expected_sha = str(entry["sha256"]).lower()
    dest = cache_dir / f"{name}.onnx"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if dest.is_file():
        actual = _sha256_file(dest)
        if actual == expected_sha:
            return dest
        print(f"[cache] SHA mismatch for {dest.name}, re-downloading...")
        dest.unlink()

    print(f"[download] {name} ({entry.get('size_mb', '?')} MB)...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 spinalml-model-zoo"})
    with urllib.request.urlopen(req) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    actual = _sha256_file(dest)
    if actual != expected_sha:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual}")
    return dest


def probe_model(path: Path, engine: str) -> Dict[str, object]:
    ir = parse_onnx_file(path)
    weights = extract_onnx_weights(path)
    canon = canonicalize_graph(ir, weights=weights)
    rep = check_graph(ir, engine=engine)
    codegen_ok = False
    codegen_err = ""
    if rep.ok:
        try:
            generate_model_scala(ir, weights=weights, engine=engine)
            codegen_ok = True
        except Exception as exc:
            codegen_err = str(exc)
    return {
        "ok": rep.ok and codegen_ok,
        "rules_applied": len(canon.applied),
        "warnings": len(canon.warnings) + len(rep.warnings),
        "nodes": rep.num_nodes,
        "errors": rep.errors + ([f"codegen: {codegen_err}"] if codegen_err else []),
        "unsupported_ops": sorted({r.op for r in rep.op_rows if not r.engine_ok}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe real ONNX Model Zoo models against spinalML onnx_bridge")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--engine", default="folded", choices=("folded", "dataflow"))
    ap.add_argument("--model", action="append", help="Filter by model name (repeatable)")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    models: List[Dict[str, object]] = manifest["models"]
    if args.model:
        wanted = set(args.model)
        models = [m for m in models if m["name"] in wanted]
        if not models:
            print(f"No matching models for: {sorted(wanted)}", file=sys.stderr)
            return 2

    print(f"{'Model':<24} {'Dtype':<6} {'Nodes':>5} {'Rules':>5} {'Status':<10} Blocking ops")
    print("-" * 100)
    for entry in models:
        path = _download_model(entry, args.cache_dir)
        info = probe_model(path, engine=args.engine)
        status = "OK" if info["ok"] else "REJECT"
        ops = ", ".join(info["unsupported_ops"]) if info["unsupported_ops"] else "-"
        print(
            f"{str(entry['name']):<24} {str(entry['dtype']):<6} {info['nodes']:>5} "
            f"{info['rules_applied']:>5} {status:<10} {ops}"
        )
        if not info["ok"]:
            for err in info["errors"][:5]:
                print(f"    -> {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
