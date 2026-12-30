# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for constant-folding canonicalization rules."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from conftest import assert_pipeline_ok, load_and_canonicalize, ort_run, save_model  # noqa: E402


def test_constant_nodes_fold_into_initializers_and_cascade(tmp_path: Path):
    rng = np.random.default_rng(11)
    w_raw = rng.normal(scale=0.3, size=(2, 2, 3)).astype(np.float32)
    b_raw = rng.normal(scale=0.2, size=(1, 3)).astype(np.float32)
    x_val = rng.normal(size=(1, 4)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    nodes = [
        helper.make_node("Constant", [], ["w_3d"], value=numpy_helper.from_array(w_raw, "w_val")),
        helper.make_node("Constant", [], ["sh_2d"], value_ints=[4, 3]),
        helper.make_node("Constant", [], ["b_c"], value=numpy_helper.from_array(b_raw, "b_val")),
        helper.make_node("Reshape", ["w_3d", "sh_2d"], ["w_2d"]),
        helper.make_node("MatMul", ["x", "w_2d"], ["mm"]),
        helper.make_node("Add", ["mm", "b_c"], ["y"]),
    ]
    path = save_model(tmp_path, "const_cascade", nodes, [x], [y])
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert sum("constant_to_initializer" in m for m in res.applied) == 3
    assert any("const_fold_reshape" in m for m in res.applied)
    assert any("fuse_matmul_bias_add" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Gemm"]

    cg = assert_pipeline_ok(ir, weights)
    got = x_val @ cg.layer_weights[0]["w"].T + cg.layer_weights[0]["b"]
    assert np.allclose(got, ort_out, atol=1e-5)


def test_const_fold_reshape_respects_allowzero_false(tmp_path: Path):
    w_raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    x_val = np.ones((1, 3), dtype=np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Reshape", ["w", "sh"], ["w_rt"], allowzero=0),
        helper.make_node("MatMul", ["x", "w_rt"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "const_reshape_zero",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_raw, "w"),
            numpy_helper.from_array(np.array([0, 4], dtype=np.int64), "sh"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("const_fold_reshape" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["MatMul"]
    cg = assert_pipeline_ok(ir, weights)
    got = x_val @ cg.layer_weights[0]["w"].T
    assert np.allclose(got, ort_out, atol=1e-5)


def test_const_fold_dequantize_scalar_and_per_channel(tmp_path: Path):
    w_q = np.array([[10, -20], [5, 15], [-8, 12]], dtype=np.int8)
    w_s = np.array([0.05, 0.1], dtype=np.float32)
    w_zp = np.array([1, -1], dtype=np.int8)
    x_val = np.array([[1.0, 2.0, -1.0]], dtype=np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    nodes = [
        helper.make_node("DequantizeLinear", ["wq", "ws", "wzp"], ["wf"], axis=1),
        helper.make_node("MatMul", ["x", "wf"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "const_dq",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_q, "wq"),
            numpy_helper.from_array(w_s, "ws"),
            numpy_helper.from_array(w_zp, "wzp"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("const_fold_dequantize" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["MatMul"]
    cg = assert_pipeline_ok(ir, weights)
    got = x_val @ cg.layer_weights[0]["w"].T
    assert np.allclose(got, ort_out, atol=1e-5)
