# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Dual-branch QDQ CNN architecture test (static per-channel weight/bias DequantizeLinear)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_qdq_dual_branch_cnn(tmp_path: Path):
    wa_q = np.array([[[[5]]], [[[-7]]]], dtype=np.int8)
    wa_s = np.array([0.05, 0.1], dtype=np.float32)
    wa_zp = np.array([0, 0], dtype=np.int8)
    wb_q = np.array([[[[3]]], [[[4]]]], dtype=np.int8)
    wb_s = np.array([0.02, 0.04], dtype=np.float32)
    wb_zp = np.array([0, 0], dtype=np.int8)
    b_q = np.array([10, -5], dtype=np.int32)
    b_s = np.array([0.01, 0.02], dtype=np.float32)
    b_zp = np.array([0, 0], dtype=np.int32)
    wfc_q = np.ones((4, 2), dtype=np.int8)
    wfc_s = np.array(0.1, dtype=np.float32)
    wfc_zp = np.array(0, dtype=np.int8)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    nodes = [
        helper.make_node("DequantizeLinear", ["wa_q", "wa_s", "wa_zp"], ["wa"], axis=0),
        helper.make_node("DequantizeLinear", ["wb_q", "wb_s", "wb_zp"], ["wb"], axis=0),
        helper.make_node("DequantizeLinear", ["b_q", "b_s", "b_zp"], ["b"], axis=0),
        helper.make_node("DequantizeLinear", ["wfc_q", "wfc_s", "wfc_zp"], ["wfc"]),
        helper.make_node("Conv", ["x", "wa", "b"], ["a0"], kernel_shape=[1, 1]),
        helper.make_node("QuantizeLinear", ["a0", "act_s", "act_zp"], ["aq"]),
        helper.make_node("DequantizeLinear", ["aq", "act_s", "act_zp"], ["a1"]),
        helper.make_node("Conv", ["x", "wb"], ["b0"], kernel_shape=[1, 1]),
        helper.make_node("Concat", ["a1", "b0"], ["cat"], axis=1),
        helper.make_node("GlobalAveragePool", ["cat"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "wfc"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "qdq_dual_branch",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(wa_q, "wa_q"),
            numpy_helper.from_array(wa_s, "wa_s"),
            numpy_helper.from_array(wa_zp, "wa_zp"),
            numpy_helper.from_array(wb_q, "wb_q"),
            numpy_helper.from_array(wb_s, "wb_s"),
            numpy_helper.from_array(wb_zp, "wb_zp"),
            numpy_helper.from_array(b_q, "b_q"),
            numpy_helper.from_array(b_s, "b_s"),
            numpy_helper.from_array(b_zp, "b_zp"),
            numpy_helper.from_array(wfc_q, "wfc_q"),
            numpy_helper.from_array(wfc_s, "wfc_s"),
            numpy_helper.from_array(wfc_zp, "wfc_zp"),
            numpy_helper.from_array(np.array(0.05, dtype=np.float32), "act_s"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "act_zp"),
        ],
    )
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert sum("const_fold_dequantize" in m for m in res.applied) == 4
    cg = assert_pipeline_ok(ir, weights)
    assert cg.output_shape == [2]
