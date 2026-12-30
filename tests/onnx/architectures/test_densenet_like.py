# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""DenseNet-like cascading 2-input Concat(axis=1) architecture test."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_densenet_like_cascading_concat(tmp_path: Path):
    rng = np.random.default_rng(602)
    growth = 2
    cur_c = 2
    hw = 4
    num_layers = 4

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cur_c, hw, hw])
    nodes = []
    inits = []
    cur = "x"

    for idx in range(num_layers):
        w_name = f"d{idx}_w"
        inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(growth, cur_c, 3, 3)).astype(np.float32), w_name))
        inits.extend([
            numpy_helper.from_array(rng.uniform(0.8, 1.2, size=(growth,)).astype(np.float32), f"d{idx}_s"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(growth,)).astype(np.float32), f"d{idx}_b"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(growth,)).astype(np.float32), f"d{idx}_m"),
            numpy_helper.from_array(rng.uniform(0.5, 1.5, size=(growth,)).astype(np.float32), f"d{idx}_v"),
        ])
        nodes.append(helper.make_node("Conv", [cur, w_name], [f"d{idx}_c"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"))
        nodes.append(helper.make_node(
            "BatchNormalization",
            [f"d{idx}_c", f"d{idx}_s", f"d{idx}_b", f"d{idx}_m", f"d{idx}_v"],
            [f"d{idx}_n"],
            epsilon=1e-5,
        ))
        nodes.append(helper.make_node("Relu", [f"d{idx}_n"], [f"d{idx}_r"]))
        nodes.append(helper.make_node("Concat", [cur, f"d{idx}_r"], [f"d{idx}_cat"], axis=1))
        cur = f"d{idx}_cat"
        cur_c += growth

    inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(3, cur_c)).astype(np.float32), "fc_w"))
    inits.append(numpy_helper.from_array(rng.normal(scale=0.1, size=(3,)).astype(np.float32), "fc_b"))
    nodes.append(helper.make_node("GlobalAveragePool", [cur], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    nodes.append(helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["y"], transB=1))
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])

    path = save_model(tmp_path, "densenet_like", nodes, [x], [y], inits=inits)
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert all(n.op != "BatchNormalization" for n in ir.nodes)
    assert len(ir.initializers) == 2 * (num_layers + 1)

    cg = assert_pipeline_ok(ir, weights)
    assert cg.input_shape == [hw, hw, 2]
    assert cg.output_shape == [3]
    assert cg.scala_code.count(".concat(") == num_layers
