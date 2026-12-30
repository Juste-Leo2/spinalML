# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for static shape normalization rules."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from conftest import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


def test_reshape_nchw_to_batch_flat_becomes_flatten(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 2, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 24])
    path = save_model(
        tmp_path,
        "reshape_flat",
        [helper.make_node("Reshape", ["x", "sh"], ["y"])],
        [x],
        [y],
        inits=[numpy_helper.from_array(np.array([1, 24], dtype=np.int64), "sh")],
    )
    ir, weights, res = load_and_canonicalize(path)
    assert any("reshape_to_flatten" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Flatten"]
    assert ir.nodes[0].attrs == {"axis": 1}
    cg = assert_pipeline_ok(ir, weights)
    assert ".flatten()" in cg.scala_code
    assert cg.output_shape == [24]


def test_reshape_non_flatten_is_untouched(tmp_path: Path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6, 4])
    path = save_model(
        tmp_path,
        "reshape_3d",
        [helper.make_node("Reshape", ["x", "sh"], ["y"])],
        [x],
        [y],
        inits=[numpy_helper.from_array(np.array([1, 6, 4], dtype=np.int64), "sh")],
    )
    ir, _, res = load_and_canonicalize(path)
    assert not any("reshape_to_flatten" in m for m in res.applied)
    assert [n.op for n in ir.nodes] == ["Reshape"]
