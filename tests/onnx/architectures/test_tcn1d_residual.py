# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""1D residual TCN-like architecture test (Conv1D + BN + LeakyRelu + Add + Tanh + GAP)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_tcn1d_residual_stack(tmp_path: Path):
    rng = np.random.default_rng(603)
    ch = 3
    length = 12
    num_blocks = 3

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, ch, length])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    nodes = []
    inits = []
    cur = "x"

    for blk in range(num_blocks):
        inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(ch, ch, 3)).astype(np.float32), f"t{blk}_w"))
        inits.extend([
            numpy_helper.from_array(rng.uniform(0.8, 1.2, size=(ch,)).astype(np.float32), f"t{blk}_s"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(ch,)).astype(np.float32), f"t{blk}_b"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(ch,)).astype(np.float32), f"t{blk}_m"),
            numpy_helper.from_array(rng.uniform(0.5, 1.5, size=(ch,)).astype(np.float32), f"t{blk}_v"),
        ])
        nodes.append(helper.make_node("Conv", [cur, f"t{blk}_w"], [f"t{blk}_c"], kernel_shape=[3], auto_pad="SAME_UPPER"))
        nodes.append(helper.make_node(
            "BatchNormalization",
            [f"t{blk}_c", f"t{blk}_s", f"t{blk}_b", f"t{blk}_m", f"t{blk}_v"],
            [f"t{blk}_n"],
            epsilon=1e-5,
        ))
        nodes.append(helper.make_node("LeakyRelu", [f"t{blk}_n"], [f"t{blk}_act"], alpha=0.1))
        nodes.append(helper.make_node("Add", [cur, f"t{blk}_act"], [f"t{blk}_out"]))
        cur = f"t{blk}_out"

    inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(2, ch)).astype(np.float32), "fc_w"))
    inits.append(numpy_helper.from_array(rng.normal(scale=0.1, size=(2,)).astype(np.float32), "fc_b"))
    nodes.append(helper.make_node("Tanh", [cur], ["th"]))
    nodes.append(helper.make_node("GlobalAveragePool", ["th"], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    nodes.append(helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["y"], transB=1))

    path = save_model(tmp_path, "tcn1d_res", nodes, [x], [y], inits=inits)
    ir, weights, res = load_and_canonicalize(path)
    assert not res.warnings
    assert all(n.op != "BatchNormalization" for n in ir.nodes)
    assert all(n.attrs.get("pads") == [1, 1] for n in ir.nodes if n.op == "Conv")

    cg = assert_pipeline_ok(ir, weights)
    assert cg.input_shape == [length, ch]
    assert cg.output_shape == [2]
    assert cg.scala_code.count(".conv1d(") == num_blocks
    assert cg.scala_code.count(".leakyReLU()") == num_blocks
    assert ".tanh()" in cg.scala_code
