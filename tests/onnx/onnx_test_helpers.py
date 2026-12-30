# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Shared ONNX test helpers reused by rules/ and architectures/ suites."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, Iterable, Tuple

import numpy as np
import pytest

CLI_DIR = Path(__file__).resolve().parents[2] / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from spinalml_cli.onnx_bridge import (  # noqa: E402
    canonicalize_graph,
    check_graph,
    format_report_text,
    generate_model_scala,
)
from spinalml_cli.onnx_bridge.parser import (  # noqa: E402
    extract_onnx_weights,
    parse_onnx_file,
)

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import helper  # noqa: E402


def save_model(
    tmp_path: Path,
    name: str,
    nodes: Iterable,
    inputs: Iterable,
    outputs: Iterable,
    inits: Iterable = (),
    opset: int = 17,
) -> Path:
    graph = helper.make_graph(list(nodes), name, list(inputs), list(outputs), initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 9
    path = tmp_path / f"{name}.onnx"
    onnx.save(model, str(path))
    return path


def ort_run(path: Path, feeds: Dict[str, np.ndarray]) -> np.ndarray:
    # Disable ORT graph fusions (e.g. dynamic INT8 MatMul) so we compare against exact float32 ONNX semantics.
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def load_and_canonicalize(path: Path, run_shape_inference: bool = True):
    ir = parse_onnx_file(path, run_shape_inference=run_shape_inference)
    weights = extract_onnx_weights(path)
    first = canonicalize_graph(ir, weights=weights)
    second = canonicalize_graph(ir, weights=weights)
    assert second.applied == [], f"Canonicalization is not idempotent: {second.applied}"
    return ir, weights, first


def assert_pipeline_ok(ir, weights, engine: str = "folded"):
    rep = check_graph(ir, engine=engine)
    assert rep.ok, format_report_text(rep)
    return generate_model_scala(ir, weights=weights, engine=engine)


def conv2d_hwc_ref(
    x_nchw: np.ndarray,
    w_ohwi: np.ndarray,
    b_o: np.ndarray | None = None,
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> np.ndarray:
    """Reference single-batch stride-1 Conv2D in SpinalML HWC layout -> NCHW for ORT comparison."""
    p_top, p_left, p_bot, p_right = pads
    x_hwc = np.transpose(x_nchw[0], (1, 2, 0))
    if any(pads):
        x_hwc = np.pad(x_hwc, ((p_top, p_bot), (p_left, p_right), (0, 0)), mode="constant")
    out_c, kh, kw, _ = w_ohwi.shape
    oh = x_hwc.shape[0] - kh + 1
    ow = x_hwc.shape[1] - kw + 1
    out = np.zeros((oh, ow, out_c), dtype=np.float32)
    for hy in range(oh):
        for hx in range(ow):
            patch = x_hwc[hy:hy + kh, hx:hx + kw, :]
            for oc in range(out_c):
                val = float(np.sum(patch * w_ohwi[oc]))
                out[hy, hx, oc] = val + (float(b_o[oc]) if b_o is not None else 0.0)
    return np.transpose(out, (2, 0, 1))[None, ...]
