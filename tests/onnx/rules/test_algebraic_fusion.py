# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for algebraic fusion rules (Conv/MatMul bias add and BatchNormalization folding)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from conftest import (  # noqa: E402
    assert_pipeline_ok,
    conv2d_hwc_ref,
    load_and_canonicalize,
    ort_run,
    save_model,
)


@pytest.mark.parametrize("has_bias", [False, True])
def test_fold_batchnorm_into_conv_matches_ort(tmp_path: Path, has_bias: bool):
    rng = np.random.default_rng(21 + int(has_bias))
    w = rng.normal(scale=0.3, size=(3, 2, 3, 3)).astype(np.float32)
    b = rng.normal(scale=0.2, size=(3,)).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, size=(3,)).astype(np.float32)
    bn_b = rng.normal(scale=0.3, size=(3,)).astype(np.float32)
    mean = rng.normal(scale=0.2, size=(3,)).astype(np.float32)
    var = rng.uniform(0.2, 2.5, size=(3,)).astype(np.float32)
    x_val = rng.normal(size=(1, 2, 5, 5)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5, 5])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 3, 3])
    conv_ins = ["x", "w", "b"] if has_bias else ["x", "w"]
    inits = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(scale, "bn_s"),
        numpy_helper.from_array(bn_b, "bn_b"),
        numpy_helper.from_array(mean, "bn_m"),
        numpy_helper.from_array(var, "bn_v"),
    ]
    if has_bias:
        inits.append(numpy_helper.from_array(b, "b"))

    nodes = [
        helper.make_node("Conv", conv_ins, ["c0"], kernel_shape=[3, 3]),
        helper.make_node("BatchNormalization", ["c0", "bn_s", "bn_b", "bn_m", "bn_v"], ["y"], epsilon=1e-4),
    ]
    path = save_model(tmp_path, f"conv_bn_{has_bias}", nodes, [x], [y], inits=inits)
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("fold_batchnorm" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Conv"]

    cg = assert_pipeline_ok(ir, weights)
    got = conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], cg.layer_weights[0]["b"])
    assert np.allclose(got, ort_out, atol=1e-5)


@pytest.mark.parametrize("trans_b", [0, 1])
def test_fold_batchnorm_into_gemm_matches_ort(tmp_path: Path, trans_b: int):
    rng = np.random.default_rng(31 + trans_b)
    w_oi = rng.normal(scale=0.3, size=(4, 5)).astype(np.float32)
    w_in = w_oi if trans_b else w_oi.T.copy()
    b = rng.normal(scale=0.2, size=(4,)).astype(np.float32)
    scale = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    bn_b = rng.normal(scale=0.2, size=(4,)).astype(np.float32)
    mean = rng.normal(scale=0.1, size=(4,)).astype(np.float32)
    var = rng.uniform(0.3, 2.0, size=(4,)).astype(np.float32)
    x_val = rng.normal(size=(1, 5)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 5])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Gemm", ["x", "w", "b"], ["g0"], transB=trans_b),
        helper.make_node("BatchNormalization", ["g0", "s", "bb", "m", "v"], ["y"], epsilon=1e-5),
    ]
    path = save_model(
        tmp_path,
        f"gemm_bn_tb{trans_b}",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_in, "w"),
            numpy_helper.from_array(b, "b"),
            numpy_helper.from_array(scale, "s"),
            numpy_helper.from_array(bn_b, "bb"),
            numpy_helper.from_array(mean, "m"),
            numpy_helper.from_array(var, "v"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("fold_batchnorm" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Gemm"]

    cg = assert_pipeline_ok(ir, weights)
    got = x_val @ cg.layer_weights[0]["w"].T + cg.layer_weights[0]["b"]
    assert np.allclose(got, ort_out, atol=1e-5)


def test_multi_consumer_conv_does_not_fuse_bias_or_batchnorm(tmp_path: Path):
    w = np.zeros((2, 1, 1, 1), dtype=np.float32)
    bias = np.ones((2, 1, 1), dtype=np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2, 2])
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c0"], kernel_shape=[1, 1]),
        helper.make_node("Add", ["c0", "b"], ["a1"]),
        helper.make_node("Add", ["c0", "a1"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "conv_multi_consumer",
        nodes,
        [x],
        [y],
        inits=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(bias, "b")],
    )
    ir, _, res = load_and_canonicalize(path)
    assert not any("fuse_conv_bias_add" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Conv", "Add", "Add"]


def test_conv_bias_broadcast_shapes_fuse(tmp_path: Path):
    rng = np.random.default_rng(55)
    w = rng.normal(scale=0.3, size=(2, 1, 1, 1)).astype(np.float32)
    b = rng.normal(scale=0.2, size=(1, 2, 1, 1)).astype(np.float32)
    x_val = rng.normal(size=(1, 1, 3, 3)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 3, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 3, 3])
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c0"], kernel_shape=[1, 1]),
        helper.make_node("Add", ["c0", "b"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "conv_bias_1c11",
        nodes,
        [x],
        [y],
        inits=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("fuse_conv_bias_add" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Conv"]
    cg = assert_pipeline_ok(ir, weights)
    got = conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], cg.layer_weights[0]["b"])
    assert np.allclose(got, ort_out, atol=1e-5)
