# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Residual MLP with LayerNormalization, Tanh, Sigmoid, and BN folding."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_mlp_layernorm_residual_block(tmp_path: Path):
    rng = np.random.default_rng(505)
    dim = 8

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, dim])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Gemm", ["x", "w1", "b1"], ["g1"], transB=1),
        helper.make_node("LayerNormalization", ["g1", "ln_s", "ln_b"], ["ln1"], axis=-1, epsilon=1e-5),
        helper.make_node("Tanh", ["ln1"], ["t1"]),
        helper.make_node("Gemm", ["t1", "w2", "b2"], ["g2"], transB=1),
        helper.make_node("Add", ["g1", "g2"], ["res"]),
        helper.make_node("Gemm", ["res", "w3", "b3"], ["out"], transB=1),
        helper.make_node("Sigmoid", ["out"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "mlp_ln_res",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(rng.normal(scale=0.3, size=(dim, dim)).astype(np.float32), "w1"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(dim,)).astype(np.float32), "b1"),
            numpy_helper.from_array(np.ones((dim,), dtype=np.float32), "ln_s"),
            numpy_helper.from_array(np.zeros((dim,), dtype=np.float32), "ln_b"),
            numpy_helper.from_array(rng.normal(scale=0.3, size=(dim, dim)).astype(np.float32), "w2"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(dim,)).astype(np.float32), "b2"),
            numpy_helper.from_array(rng.normal(scale=0.3, size=(4, dim)).astype(np.float32), "w3"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(4,)).astype(np.float32), "b3"),
        ],
    )
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    cg = assert_pipeline_ok(ir, weights)
    assert ".layerNorm1d()" in cg.scala_code
    assert ".tanh()" in cg.scala_code
    assert ".sigmoid()" in cg.scala_code
    assert cg.output_shape == [4]
