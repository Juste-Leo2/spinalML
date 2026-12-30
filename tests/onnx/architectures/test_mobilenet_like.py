# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""MobileNet-like block expected to be rejected cleanly by checker (depthwise + ReLU6)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import check_graph  # noqa: E402
from onnx_test_helpers import load_and_canonicalize, save_model  # noqa: E402


def test_mobilenet_depthwise_relu6_rejected_cleanly(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])
    nodes = [
        helper.make_node("Conv", ["x", "w_dw"], ["c_dw"], kernel_shape=[3, 3], group=4, auto_pad="SAME_UPPER"),
        helper.make_node("Clip", ["c_dw", "cmin", "cmax"], ["y"]),
    ]
    path = save_model(
        tmp_path,
        "mobilenet_block",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.zeros((4, 1, 3, 3), dtype=np.float32), "w_dw"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cmin"),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), "cmax"),
        ],
    )
    ir, _, _ = load_and_canonicalize(path)
    rep = check_graph(ir, engine="folded")
    assert not rep.ok
    assert any("group=4" in e for e in rep.errors)
    assert any("Clip" in e for e in rep.errors)
