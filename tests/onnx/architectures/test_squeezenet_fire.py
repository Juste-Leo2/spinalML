# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""SqueezeNet-like Fire module architecture test (squeeze 1x1 -> dual expand 1x1 + 3x3 -> concat)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, conv2d_hwc_ref, load_and_canonicalize, ort_run, save_model  # noqa: E402


def test_squeezenet_fire_module_matches_ort(tmp_path: Path):
    rng = np.random.default_rng(601)
    x_val = rng.normal(size=(1, 3, 4, 4)).astype(np.float32)

    ws = rng.normal(scale=0.3, size=(2, 3, 1, 1)).astype(np.float32)
    bs = rng.normal(scale=0.1, size=(2,)).astype(np.float32)
    we1 = rng.normal(scale=0.3, size=(2, 2, 1, 1)).astype(np.float32)
    we3 = rng.normal(scale=0.3, size=(3, 2, 3, 3)).astype(np.float32)
    bn_s = rng.uniform(0.7, 1.3, size=(3,)).astype(np.float32)
    bn_b = rng.normal(scale=0.1, size=(3,)).astype(np.float32)
    bn_m = rng.normal(scale=0.1, size=(3,)).astype(np.float32)
    bn_v = rng.uniform(0.5, 1.5, size=(3,)).astype(np.float32)
    w_fc = rng.normal(scale=0.3, size=(4, 5)).astype(np.float32)
    b_fc = rng.normal(scale=0.1, size=(4,)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Conv", ["x", "ws", "bs"], ["sq0"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["sq0"], ["sq1"]),
        # Expand 1x1
        helper.make_node("Conv", ["sq1", "we1"], ["e1_0"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["e1_0"], ["e1_1"]),
        # Expand 3x3 with explicit zero Pad + BN
        helper.make_node("Pad", ["sq1", "pads3"], ["sq_pad"], mode="constant"),
        helper.make_node("Conv", ["sq_pad", "we3"], ["e3_0"], kernel_shape=[3, 3]),
        helper.make_node("BatchNormalization", ["e3_0", "bn_s", "bn_b", "bn_m", "bn_v"], ["e3_n"], epsilon=1e-5),
        helper.make_node("Relu", ["e3_n"], ["e3_1"]),
        # Merge + classifier head
        helper.make_node("Concat", ["e1_1", "e3_1"], ["fire"], axis=1),
        helper.make_node("GlobalAveragePool", ["fire"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "wfc", "bfc"], ["y"], transB=1),
    ]
    path = save_model(
        tmp_path,
        "squeezenet_fire",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(ws, "ws"),
            numpy_helper.from_array(bs, "bs"),
            numpy_helper.from_array(we1, "we1"),
            numpy_helper.from_array(we3, "we3"),
            numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads3"),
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
        "Conv", "Relu", "Conv", "Relu", "Conv", "Relu", "Concat", "GlobalAveragePool", "Flatten", "Gemm"
    ]
    cg = assert_pipeline_ok(ir, weights)

    sq = np.maximum(conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], cg.layer_weights[0]["b"]), 0.0)
    e1 = np.maximum(conv2d_hwc_ref(sq, cg.layer_weights[2]["w"]), 0.0)
    e3 = np.maximum(conv2d_hwc_ref(sq, cg.layer_weights[4]["w"], cg.layer_weights[4]["b"], pads=(1, 1, 1, 1)), 0.0)
    gap = np.concatenate([e1, e3], axis=1).mean(axis=(2, 3))
    got = gap @ cg.layer_weights[9]["w"].T + cg.layer_weights[9]["b"]
    assert np.allclose(got, ort_out, atol=1e-5)
