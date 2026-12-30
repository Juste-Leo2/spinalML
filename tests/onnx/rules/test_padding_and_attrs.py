# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for padding folding, auto_pad normalization, and Clip-to-Relu rules."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import check_graph  # noqa: E402
from conftest import (  # noqa: E402
    assert_pipeline_ok,
    conv2d_hwc_ref,
    load_and_canonicalize,
    ort_run,
    save_model,
)


def test_pad_constant_zero_folds_into_conv_and_merges(tmp_path: Path):
    rng = np.random.default_rng(71)
    w = rng.normal(scale=0.3, size=(2, 1, 3, 3)).astype(np.float32)
    x_val = rng.normal(size=(1, 1, 4, 4)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    nodes = [
        helper.make_node("Pad", ["x", "pad_vals"], ["xp"], mode="constant"),
        helper.make_node("Conv", ["xp", "w"], ["y"], kernel_shape=[3, 3], pads=[0, 1, 0, 1]),
    ]
    path = save_model(
        tmp_path,
        "pad_conv",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w, "w"),
            numpy_helper.from_array(np.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=np.int64), "pad_vals"),
        ],
    )
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("fold_pad_into_conv" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Conv"]
    assert ir.nodes[0].attrs["pads"] == [1, 1, 1, 1]

    cg = assert_pipeline_ok(ir, weights)
    assert "padding = 1" in cg.scala_code
    got = conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], pads=(1, 1, 1, 1))
    assert np.allclose(got, ort_out, atol=1e-5)


@pytest.mark.parametrize("mode,const_val", [("reflect", 0.0), ("constant", 1.0)])
def test_pad_non_zero_or_reflect_does_not_fold(tmp_path: Path, mode: str, const_val: float):
    w = np.zeros((2, 1, 3, 3), dtype=np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    pad_ins = ["x", "pad_vals"]
    inits = [
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pad_vals"),
    ]
    if mode == "constant":
        pad_ins.append("cv")
        inits.append(numpy_helper.from_array(np.array(const_val, dtype=np.float32), "cv"))
    nodes = [
        helper.make_node("Pad", pad_ins, ["xp"], mode=mode),
        helper.make_node("Conv", ["xp", "w"], ["y"], kernel_shape=[3, 3]),
    ]
    path = save_model(tmp_path, f"pad_nofold_{mode}", nodes, [x], [y], inits=inits)
    ir, _, res = load_and_canonicalize(path)
    assert not any("fold_pad_into_conv" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Pad", "Conv"]


@pytest.mark.parametrize(
    "auto_pad,expected_pads",
    [
        ("VALID", [0, 0, 0, 0]),
        ("SAME_UPPER", [1, 1, 1, 1]),
        ("SAME_LOWER", [1, 1, 1, 1]),
    ],
)
def test_normalize_conv_auto_pad_matches_ort(tmp_path: Path, auto_pad: str, expected_pads: list):
    rng = np.random.default_rng(91)
    w = rng.normal(scale=0.3, size=(2, 1, 3, 3)).astype(np.float32)
    x_val = rng.normal(size=(1, 1, 4, 4)).astype(np.float32)
    out_hw = 2 if auto_pad == "VALID" else 4

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, out_hw, out_hw])
    nodes = [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], auto_pad=auto_pad)]
    path = save_model(tmp_path, f"autopad_{auto_pad}", nodes, [x], [y], inits=[numpy_helper.from_array(w, "w")])
    ort_out = ort_run(path, {"x": x_val})

    ir, weights, res = load_and_canonicalize(path)
    assert any("normalize_conv_auto_pad" in m for m in res.applied)
    assert ir.nodes[0].attrs["auto_pad"] == "NOTSET"
    assert ir.nodes[0].attrs["pads"] == expected_pads

    cg = assert_pipeline_ok(ir, weights)
    got = conv2d_hwc_ref(x_val, cg.layer_weights[0]["w"], pads=tuple(expected_pads))
    assert np.allclose(got, ort_out, atol=1e-5)


def test_clip_zero_unbounded_becomes_relu_and_relu6_stays_clip(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    x_val = np.array([[-2.0, -0.5, 0.0, 3.5]], dtype=np.float32)

    p_relu = save_model(
        tmp_path,
        "clip_relu",
        [helper.make_node("Clip", ["x", "cmin"], ["y"])],
        [x],
        [y],
        inits=[numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cmin")],
    )
    ir, weights, res = load_and_canonicalize(p_relu)
    assert any("clip_to_relu" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Relu"]
    cg = assert_pipeline_ok(ir, weights)
    assert ".relu()" in cg.scala_code
    assert np.allclose(np.maximum(x_val, 0.0), ort_run(p_relu, {"x": x_val}), atol=1e-6)

    p_relu6 = save_model(
        tmp_path,
        "clip_relu6",
        [helper.make_node("Clip", ["x", "cmin", "cmax"], ["y"])],
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cmin"),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), "cmax"),
        ],
    )
    ir6, _, res6 = load_and_canonicalize(p_relu6)
    assert not any("clip_to_relu" in m for m in res6.applied)
    assert [n.op for n in ir6.nodes] == ["Clip"]
    # Bounded Clip(0, 6) cannot fold to Relu and must be rejected by checker.
    rep6 = check_graph(ir6, engine="folded")
    assert not rep6.ok
    assert any("Clip" in e for e in rep6.errors)
