# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Transformer-like block expected to be rejected cleanly by checker (act MatMul + Gelu)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import check_graph  # noqa: E402
from onnx_test_helpers import load_and_canonicalize, save_model  # noqa: E402


def test_transformer_block_rejected_cleanly(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8])
    nodes = [
        helper.make_node("LayerNormalization", ["x", "ln_s", "ln_b"], ["xn"], axis=-1),
        helper.make_node("MatMul", ["xn", "wq"], ["q"]),
        helper.make_node("MatMul", ["xn", "wk"], ["k"]),
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "kt"], ["scores"]),
        helper.make_node("Softmax", ["scores"], ["attn"], axis=-1),
        helper.make_node("MatMul", ["attn", "xn"], ["ctx"]),
        helper.make_node("Gelu", ["ctx"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "transformer_block",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.ones((8,), dtype=np.float32), "ln_s"),
            numpy_helper.from_array(np.zeros((8,), dtype=np.float32), "ln_b"),
            numpy_helper.from_array(np.zeros((8, 8), dtype=np.float32), "wq"),
            numpy_helper.from_array(np.zeros((8, 8), dtype=np.float32), "wk"),
        ],
        opset=20,
    )
    ir, _, _ = load_and_canonicalize(path, run_shape_inference=False)
    rep = check_graph(ir, engine="folded")
    assert not rep.ok
    assert any("Transpose" in e for e in rep.errors)
    assert any("Gelu" in e for e in rep.errors)
    assert any("activation x activation MatMul" in e for e in rep.errors)
