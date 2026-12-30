# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""1D signal CNN architecture test (NCL Conv1D + BN + LeakyRelu + MaxPool1D + GAP + Gemm)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_conv1d_signal_classifier(tmp_path: Path):
    rng = np.random.default_rng(404)
    w1 = rng.normal(scale=0.3, size=(4, 2, 3)).astype(np.float32)
    s1 = rng.uniform(0.7, 1.3, size=(4,)).astype(np.float32)
    b1 = rng.normal(scale=0.2, size=(4,)).astype(np.float32)
    m1 = rng.normal(scale=0.1, size=(4,)).astype(np.float32)
    v1 = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    w2 = rng.normal(scale=0.3, size=(3, 4, 3)).astype(np.float32)
    w_fc = rng.normal(scale=0.3, size=(2, 3)).astype(np.float32)
    b_fc = rng.normal(scale=0.1, size=(2,)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], kernel_shape=[3]),
        helper.make_node("BatchNormalization", ["c1", "s1", "b1", "m1", "v1"], ["n1"], epsilon=1e-5),
        helper.make_node("LeakyRelu", ["n1"], ["r1"], alpha=0.1),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2], strides=[2]),
        helper.make_node("Conv", ["p1", "w2"], ["c2"], kernel_shape=[3]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "wfc", "bfc"], ["y"], transB=1),
    ]
    path = save_model(
        tmp_path,
        "conv1d_cls",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(s1, "s1"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(m1, "m1"),
            numpy_helper.from_array(v1, "v1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(w_fc, "wfc"),
            numpy_helper.from_array(b_fc, "bfc"),
        ],
    )
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert all(n.op != "BatchNormalization" for n in ir.nodes)
    cg = assert_pipeline_ok(ir, weights)
    assert ".conv1d(" in cg.scala_code
    assert ".maxPool1d(" in cg.scala_code
    assert ".avgPool1d(" in cg.scala_code
    assert cg.input_shape == [16, 2]
    assert cg.output_shape == [2]
