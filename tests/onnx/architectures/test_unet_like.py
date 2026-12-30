# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""U-Net-like encoder-decoder block expected to be rejected cleanly (Resize / ConvTranspose)."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import check_graph  # noqa: E402
from onnx_test_helpers import load_and_canonicalize, save_model  # noqa: E402


def test_unet_resize_and_convtranspose_rejected_cleanly(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 8])
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["enc"], kernel_shape=[3, 3], auto_pad="SAME_UPPER"),
        helper.make_node("MaxPool", ["enc"], ["low"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("ConvTranspose", ["low", "wt"], ["up1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Resize", ["up1", "roi", "scales"], ["y"], mode="nearest"),
    ]
    path = save_model(
        tmp_path,
        "unet_block",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(np.zeros((2, 2, 3, 3), dtype=np.float32), "w1"),
            numpy_helper.from_array(np.zeros((2, 2, 2, 2), dtype=np.float32), "wt"),
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
            numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales"),
        ],
    )
    ir, _, _ = load_and_canonicalize(path)
    rep = check_graph(ir, engine="folded")
    assert not rep.ok
    assert any("ConvTranspose" in e for e in rep.errors)
    assert any("Resize" in e for e in rep.errors)
