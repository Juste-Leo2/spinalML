# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Deep residual CNN architecture test (verifies scaling, pruning, and DAG checks)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from onnx_test_helpers import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_deep_resnet_like_scales_past_old_64_iter_cap(tmp_path: Path):
    """32 residual blocks with Conv3x3(SAME_UPPER) + BN + Relu + Add (>200 raw nodes)."""
    rng = np.random.default_rng(101)
    ch = 2
    hw = 4
    num_blocks = 32

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, ch, hw, hw])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    nodes = []
    inits = []

    def _add_bn(prefix: str, in_name: str, out_name: str) -> None:
        inits.extend([
            numpy_helper.from_array(rng.uniform(0.8, 1.2, size=(ch,)).astype(np.float32), f"{prefix}_s"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(ch,)).astype(np.float32), f"{prefix}_b"),
            numpy_helper.from_array(rng.normal(scale=0.1, size=(ch,)).astype(np.float32), f"{prefix}_m"),
            numpy_helper.from_array(rng.uniform(0.5, 1.5, size=(ch,)).astype(np.float32), f"{prefix}_v"),
        ])
        nodes.append(
            helper.make_node(
                "BatchNormalization",
                [in_name, f"{prefix}_s", f"{prefix}_b", f"{prefix}_m", f"{prefix}_v"],
                [out_name],
                epsilon=1e-5,
            )
        )

    cur = "x"
    for blk in range(num_blocks):
        w1 = f"b{blk}_w1"
        w2 = f"b{blk}_w2"
        inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(ch, ch, 3, 3)).astype(np.float32), w1))
        inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(ch, ch, 3, 3)).astype(np.float32), w2))
        nodes.append(helper.make_node("Conv", [cur, w1], [f"b{blk}_c1"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"))
        _add_bn(f"b{blk}_bn1", f"b{blk}_c1", f"b{blk}_n1")
        nodes.append(helper.make_node("Relu", [f"b{blk}_n1"], [f"b{blk}_r1"]))
        nodes.append(helper.make_node("Conv", [f"b{blk}_r1", w2], [f"b{blk}_c2"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"))
        _add_bn(f"b{blk}_bn2", f"b{blk}_c2", f"b{blk}_n2")
        nodes.append(helper.make_node("Add", [cur, f"b{blk}_n2"], [f"b{blk}_add"]))
        nodes.append(helper.make_node("Relu", [f"b{blk}_add"], [f"b{blk}_out"]))
        cur = f"b{blk}_out"

    inits.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(3, ch)).astype(np.float32), "fc_w"))
    inits.append(numpy_helper.from_array(rng.normal(scale=0.1, size=(3,)).astype(np.float32), "fc_b"))
    nodes.append(helper.make_node("GlobalAveragePool", [cur], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    nodes.append(helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["y"], transB=1))

    raw_init_count = len(inits)
    path = save_model(tmp_path, "deep_resnet", nodes, [x], [y], inits=inits)
    ir, weights, res = load_and_canonicalize(path)

    assert not res.warnings, f"Unexpected warnings (hit max_iterations?): {res.warnings}"
    assert len(res.applied) > 64
    assert all(n.op != "BatchNormalization" for n in ir.nodes)
    assert all(n.attrs.get("auto_pad", "NOTSET") == "NOTSET" for n in ir.nodes if n.op == "Conv")
    # Every BN initializer + old Conv weight should have been pruned after fusion.
    assert len(ir.initializers) < raw_init_count
    assert len(ir.initializers) == 2 * (2 * num_blocks + 1)

    cg = assert_pipeline_ok(ir, weights)
    assert cg.input_shape == [hw, hw, ch]
    assert cg.output_shape == [3]
    assert len(cg.layer_weights) == 2 * num_blocks + 1
