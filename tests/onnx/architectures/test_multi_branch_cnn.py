# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Dual-branch Inception-style CNN architecture test (Pad, BN, Clip->Relu, Concat, GAP)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, conv2d_hwc_ref, load_and_canonicalize, ort_run, save_model  # noqa: E402


def test_dual_branch_cnn_with_pad_bn_clip_concat_gap(tmp_path: Path):
    rng = np.random.default_rng(202)
    x_val = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)

    w_a = rng.normal(scale=0.3, size=(2, 2, 1, 1)).astype(np.float32)
    w_b = rng.normal(scale=0.3, size=(3, 2, 3, 3)).astype(np.float32)
    bn_s = rng.uniform(0.7, 1.3, size=(3,)).astype(np.float32)
    bn_b = rng.normal(scale=0.2, size=(3,)).astype(np.float32)
    bn_m = rng.normal(scale=0.1, size=(3,)).astype(np.float32)
    bn_v = rng.uniform(0.5, 1.5, size=(3,)).astype(np.float32)
    w_fc = rng.normal(scale=0.3, size=(4, 5)).astype(np.float32)
    b_fc = rng.normal(scale=0.1, size=(4,)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Constant", [], ["cmin"], value=numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cmin_v")),
        helper.make_node("Constant", [], ["pads_3x3"], value_ints=[0, 0, 1, 1, 0, 0, 1, 1]),
        # Branch A: 1x1 conv + Clip(0, +inf)
        helper.make_node("Conv", ["x", "wa"], ["a0"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["a0", "cmin"], ["a1"]),
        # Branch B: explicit zero Pad + 3x3 conv + BN + Relu
        helper.make_node("Pad", ["x", "pads_3x3"], ["xb"], mode="constant"),
        helper.make_node("Conv", ["xb", "wb"], ["b0"], kernel_shape=[3, 3]),
        helper.make_node("BatchNormalization", ["b0", "bn_s", "bn_b", "bn_m", "bn_v"], ["b1"], epsilon=1e-5),
        helper.make_node("Relu", ["b1"], ["b2"]),
        # Merge + head
        helper.make_node("Concat", ["a1", "b2"], ["cat"], axis=1),
        helper.make_node("GlobalAveragePool", ["cat"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "wfc", "bfc"], ["y"], transB=1),
    ]
    path = save_model(
        tmp_path,
        "dual_branch_cnn",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_a, "wa"),
            numpy_helper.from_array(w_b, "wb"),
            numpy_helper.from_array(bn_s, "bn_s"),
            numpy_helper.from_array(bn_b, "bn_b"),
            numpy_helper.from_array(bn_m, "bn_m"),
            numpy_helper.from_array(bn_v, "bn_v"),
            numpy_helper.from_array(w_fc, "wfc"),
            numpy_helper.from_array(b_fc, "bfc"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert [n.op for n in ir.nodes] == [
        "Conv", "Relu", "Conv", "Relu", "Concat", "GlobalAveragePool", "Flatten", "Gemm"
    ]

    cg = assert_pipeline_ok(ir, weights)
    assert cg.layer_parents == {0: None, 2: None, 7: 2} or cg.layer_parents[0] is None and cg.layer_parents[2] is None
    assert "axis = -1" in cg.scala_code

    a = np.maximum(conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"]), 0.0)
    b = np.maximum(conv2d_hwc_ref(x_val, cg.layer_weights[2]["w"], cg.layer_weights[2]["b"], pads=(1, 1, 1, 1)), 0.0)
    cat = np.concatenate([a, b], axis=1)
    gap = cat.mean(axis=(2, 3))
    got = gap @ cg.layer_weights[7]["w"].T + cg.layer_weights[7]["b"]
    assert np.allclose(got, ort_out, atol=1e-5)
