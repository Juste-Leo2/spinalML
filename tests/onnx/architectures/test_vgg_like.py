# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""VGG-style stacked CNN architecture test (Conv+BN+Relu blocks, MaxPool, Dropout, Softmax)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, conv2d_hwc_ref, load_and_canonicalize, ort_run, save_model  # noqa: E402


def test_vgg_like_stacked_cnn_matches_ort(tmp_path: Path):
    rng = np.random.default_rng(303)
    x_val = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)

    w1 = rng.normal(scale=0.3, size=(3, 2, 3, 3)).astype(np.float32)
    w2 = rng.normal(scale=0.3, size=(4, 3, 3, 3)).astype(np.float32)
    s2 = rng.uniform(0.6, 1.4, size=(4,)).astype(np.float32)
    b2 = rng.normal(scale=0.2, size=(4,)).astype(np.float32)
    m2 = rng.normal(scale=0.1, size=(4,)).astype(np.float32)
    v2 = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    w_fc = rng.normal(scale=0.2, size=(3, 16)).astype(np.float32)
    b_fc = rng.normal(scale=0.1, size=(3,)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2"], ["c2"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"),
        helper.make_node("BatchNormalization", ["c2", "s2", "b2", "m2", "v2"], ["n2"], epsilon=1e-5),
        helper.make_node("Relu", ["n2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p1"], ["f1"], axis=1),
        helper.make_node("Dropout", ["f1"], ["d1"]),
        helper.make_node("Gemm", ["d1", "wfc", "bfc"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["y"], axis=1),
    ]
    path = save_model(
        tmp_path,
        "vgg_like",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(s2, "s2"),
            numpy_helper.from_array(b2, "b2"),
            numpy_helper.from_array(m2, "m2"),
            numpy_helper.from_array(v2, "v2"),
            numpy_helper.from_array(w_fc, "wfc"),
            numpy_helper.from_array(b_fc, "bfc"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert [n.op for n in ir.nodes] == [
        "Conv", "Relu", "Conv", "Relu", "MaxPool", "Flatten", "Dropout", "Gemm", "Softmax"
    ]
    cg = assert_pipeline_ok(ir, weights)
    assert ".softmax()" in cg.scala_code

    r1 = np.maximum(conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], pads=(1, 1, 1, 1)), 0.0)
    r2 = np.maximum(conv2d_hwc_ref(r1, cg.layer_weights[2]["w"], cg.layer_weights[2]["b"], pads=(1, 1, 1, 1)), 0.0)
    r2_hwc = np.transpose(r2[0], (1, 2, 0))
    p_hwc = np.zeros((2, 2, 4), dtype=np.float32)
    for py in range(2):
        for px in range(2):
            p_hwc[py, px] = r2_hwc[py * 2:py * 2 + 2, px * 2:px * 2 + 2].max(axis=(0, 1))
    logits = p_hwc.reshape(1, -1) @ cg.layer_weights[6]["w"].T + cg.layer_weights[6]["b"]
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    got = ex / ex.sum(axis=1, keepdims=True)
    assert np.allclose(got, ort_out, atol=1e-5)
