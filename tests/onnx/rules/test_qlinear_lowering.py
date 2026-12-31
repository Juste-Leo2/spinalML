# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for QLinear* lowering rules and embedded scale extraction (no --calib needed)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import generate_model_scala, quantize_layers_i8  # noqa: E402
from conftest import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_qlinear_conv_matmul_add_gap_lower_and_preserve_scales(tmp_path: Path):
    w_c = np.array([[[[2, -3], [1, 4]]], [[[-5, 2], [3, -1]]]], dtype=np.int8)
    w_cs = np.array([0.05, 0.1], dtype=np.float32)
    w_czp = np.array([0, 0], dtype=np.int8)
    b_c = np.array([10, -20], dtype=np.int32)

    w_m = np.array([[4, -2, 1], [3, 5, -4]], dtype=np.int8)
    w_ms = np.array([0.02, 0.04, 0.06], dtype=np.float32)
    w_mzp = np.array([0, 0, 0], dtype=np.int8)
    b_m = np.array([[10, 20, 30]], dtype=np.uint8)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "xs", "xzp"], ["xq"]),
        helper.make_node(
            "QLinearConv",
            ["xq", "xs", "xzp", "wc", "wcs", "wczp", "cs", "czp", "bc"],
            ["cq"],
            kernel_shape=[2, 2],
        ),
        helper.make_node(
            "QLinearGlobalAveragePool",
            ["cq", "cs", "czp", "gs", "gzp"],
            ["gq"],
            domain="com.microsoft",
        ),
        helper.make_node("Flatten", ["gq"], ["fq"], axis=1),
        helper.make_node(
            "QLinearMatMul",
            ["fq", "gs", "gzp", "wm", "wms", "wmzp", "ms", "mzp"],
            ["mq"],
        ),
        helper.make_node(
            "QLinearAdd",
            ["mq", "ms", "mzp", "bm", "bms", "bmzp", "ys", "yzp"],
            ["yq"],
            domain="com.microsoft",
        ),
        helper.make_node("DequantizeLinear", ["yq", "ys", "yzp"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "qlinear_chain",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.array(0.25, dtype=np.float32), "xs"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "xzp"),
            numpy_helper.from_array(w_c, "wc"),
            numpy_helper.from_array(w_cs, "wcs"),
            numpy_helper.from_array(w_czp, "wczp"),
            numpy_helper.from_array(b_c, "bc"),
            numpy_helper.from_array(np.array(0.5, dtype=np.float32), "cs"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "czp"),
            numpy_helper.from_array(np.array(0.4, dtype=np.float32), "gs"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "gzp"),
            numpy_helper.from_array(w_m, "wm"),
            numpy_helper.from_array(w_ms, "wms"),
            numpy_helper.from_array(w_mzp, "wmzp"),
            numpy_helper.from_array(np.array(0.8, dtype=np.float32), "ms"),
            numpy_helper.from_array(np.array(12, dtype=np.uint8), "mzp"),
            numpy_helper.from_array(b_m, "bm"),
            numpy_helper.from_array(np.array(0.01, dtype=np.float32), "bms"),
            numpy_helper.from_array(np.array(10, dtype=np.uint8), "bmzp"),
            numpy_helper.from_array(np.array(0.9, dtype=np.float32), "ys"),
            numpy_helper.from_array(np.array(15, dtype=np.uint8), "yzp"),
        ],
    )
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    # QLinearConv with UINT8 zero_point=0 gets an explicit Relu; QLinearMatMul with zero_point=12/15 does not.
    assert [n.op for n in ir.nodes] == [
        "QuantizeLinear", "Conv", "Relu", "GlobalAveragePool", "Flatten", "Gemm", "DequantizeLinear"
    ]

    cg = assert_pipeline_ok(ir, weights)
    # QuantizeLinear is pass-through in codegen, so Conv=0, Relu=1, GAP=2, Flatten=3, Gemm=4.
    assert cg.layer_qparams[0]["in_scale"] == pytest.approx(0.25)
    assert cg.layer_qparams[0]["out_scale"] == pytest.approx(0.5)
    assert cg.layer_qparams[4]["in_scale"] == pytest.approx(0.4)
    assert cg.layer_qparams[4]["out_scale"] == pytest.approx(0.9)
    assert cg.layer_qparams[4]["out_zp"] == 15

    # quantize_layers_i8 uses embedded scales directly without --calib.
    q = quantize_layers_i8(cg.layer_weights, layer_parents=cg.layer_parents, layer_qparams=cg.layer_qparams)
    assert q[0].in_scale == pytest.approx(0.25)
    assert q[0].out_scale == pytest.approx(0.5)
    assert q[4].in_scale == pytest.approx(0.4)
    assert q[4].out_scale == pytest.approx(0.9)

    # Verify dequantized per-channel Conv weight and int32 bias math.
    expected_w0 = w_c[0].astype(np.float32) * w_cs[0]
    assert np.allclose(np.transpose(cg.layer_weights[0]["w"][0], (2, 0, 1)), expected_w0, atol=1e-6)
    expected_bc = b_c.astype(np.float32) * (0.25 * w_cs)
    assert np.allclose(cg.layer_weights[0]["b"], expected_bc, atol=1e-6)

    # Verify QLinearAdd fused bias math: (b_m - 10) * 0.01 = [0.0, 0.1, 0.2]
    assert np.allclose(cg.layer_weights[4]["b"], np.array([0.0, 0.1, 0.2], dtype=np.float32), atol=1e-6)


def test_qlinear_conv_signed_int8_zp_zero_does_not_insert_relu(tmp_path: Path):
    w_c = np.ones((1, 1, 1, 1), dtype=np.int8)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "xs", "xzp"], ["xq"]),
        helper.make_node(
            "QLinearConv",
            ["xq", "xs", "xzp", "wc", "wcs", "wczp", "cs", "czp"],
            ["cq"],
            kernel_shape=[1, 1],
        ),
        helper.make_node("DequantizeLinear", ["cq", "cs", "czp"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "qlinear_signed",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "xs"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "xzp"),
            numpy_helper.from_array(w_c, "wc"),
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "wcs"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "wczp"),
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "cs"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "czp"),
        ],
    )
    ir, _, _ = load_and_canonicalize(path)
    assert [n.op for n in ir.nodes] == ["QuantizeLinear", "Conv", "DequantizeLinear"]


def test_concat_unifies_branch_qparams_and_silences_absorbed_warnings(tmp_path):
    w_1x1 = np.ones((2, 1, 1, 1), dtype=np.int8)
    w_out = np.ones((2, 4, 1, 1), dtype=np.int8)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "xs", "xzp"], ["xq"]),
        helper.make_node(
            "QLinearConv",
            ["xq", "xs", "xzp", "wa", "ws", "wzp", "sa", "zp0"],
            ["aq"],
            kernel_shape=[1, 1],
        ),
        helper.make_node(
            "QLinearConv",
            ["xq", "xs", "xzp", "wb", "ws", "wzp", "sb", "zp0"],
            ["bq"],
            kernel_shape=[1, 1],
        ),
        helper.make_node("DequantizeLinear", ["aq", "sa", "zp0"], ["af"]),
        helper.make_node("DequantizeLinear", ["bq", "sb", "zp0"], ["bf"]),
        helper.make_node("Concat", ["af", "bf"], ["cf"], axis=1),
        helper.make_node("QuantizeLinear", ["cf", "sb", "zp0"], ["cq"]),
        helper.make_node(
            "QLinearConv",
            ["cq", "sb", "zp0", "wc", "ws", "wzp", "sc", "zp0"],
            ["yq"],
            kernel_shape=[1, 1],
        ),
        helper.make_node("DequantizeLinear", ["yq", "sc", "zp0"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "qlinear_concat_unify",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.array(0.5, dtype=np.float32), "xs"),
            numpy_helper.from_array(np.array(12, dtype=np.int8), "xzp"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "zp0"),
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "ws"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "wzp"),
            numpy_helper.from_array(np.array(2.0, dtype=np.float32), "sa"),
            numpy_helper.from_array(np.array(5.0, dtype=np.float32), "sb"),
            numpy_helper.from_array(np.array(3.0, dtype=np.float32), "sc"),
            numpy_helper.from_array(w_1x1, "wa"),
            numpy_helper.from_array(w_1x1, "wb"),
            numpy_helper.from_array(w_out, "wc"),
        ],
    )
    ir, weights, canon = load_and_canonicalize(path)
    assert any("unify_concat_qparams" in m for m in canon.applied)

    cg = generate_model_scala(ir, weights=weights)
    # Branch A (originally 2.0) and Branch B (5.0) both unified to Concat QuantizeLinear scale 5.0.
    assert cg.layer_qparams[0]["out_scale"] == pytest.approx(5.0)
    assert cg.layer_qparams[1]["out_scale"] == pytest.approx(5.0)
    assert cg.layer_qparams[3]["in_scale"] == pytest.approx(5.0)

    # Absorbed symmetric Q/DQ nodes are quiet; non-zero input zero_point stays warned.
    assert len(cg.warnings) == 1
    assert "zero_point=12" in cg.warnings[0]
