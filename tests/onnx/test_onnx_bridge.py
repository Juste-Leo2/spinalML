# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for the ONNX -> SpinalML IR bridge and compatibility checker."""

from pathlib import Path
import sys

import numpy as np
import pytest

CLI_DIR = Path(__file__).resolve().parents[2] / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from spinalml_cli.onnx_bridge import (  # noqa: E402
    OpStatus,
    SpinalIrGraph,
    check_graph,
    compute_catalog_coverage,
    format_report_text,
)
from spinalml_cli.onnx_bridge.parser import get_onnx_catalog, parse_onnx_file  # noqa: E402

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def _save_model(tmp_path: Path, name: str, nodes, inputs, outputs, inits=()):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / f"{name}.onnx"
    onnx.save(model, str(path))
    return path


def test_catalog_coverage_reports_real_onnx_schemas():
    catalog = get_onnx_catalog()
    assert len(catalog) > 100
    cov = compute_catalog_coverage(catalog)
    assert cov["catalog_total"] == len(catalog)
    assert cov["direct"] >= 18
    assert cov["folded"] >= 4
    assert cov["ops_only"] >= 10


def test_compatible_cnn_concat_graph_and_engine_rules(tmp_path: Path):
    w1 = numpy_helper.from_array(np.zeros((3, 3, 1, 1), dtype=np.float32), name="w1")
    w2 = numpy_helper.from_array(np.zeros((5, 3, 1, 1), dtype=np.float32), name="w2")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 4, 4])
    # Channel-axis Concat (axis=-1 on rank-4)
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], name="conv_a", kernel_shape=[1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu_a"),
        helper.make_node("Conv", ["x", "w2"], ["c2"], name="conv_b", kernel_shape=[1, 1]),
        helper.make_node("Dropout", ["c2"], ["d2"], name="drop_b"),
        helper.make_node("Concat", ["r1", "d2"], ["y"], name="cat_ch", axis=-1),
    ]
    path = _save_model(tmp_path, "cnn_concat", nodes, [x], [y], inits=[w1, w2])
    ir = parse_onnx_file(path)

    # IR JSON round-trip with zero ONNX dependency
    ir_path = tmp_path / "cnn_concat.ir.json"
    ir.save_json(ir_path)
    loaded = SpinalIrGraph.load_json(ir_path)
    assert loaded.name == "cnn_concat"
    assert len(loaded.nodes) == 5
    assert loaded.total_weight_bytes() == (3 * 3 + 5 * 3) * 4

    rep_folded = check_graph(loaded, engine="folded")
    assert rep_folded.ok, format_report_text(rep_folded)

    rep_dataflow = check_graph(loaded, engine="dataflow")
    assert not rep_dataflow.ok
    assert any("folded" in e for e in rep_dataflow.errors)


def test_incompatible_graph_reports_all_missing_ops_and_constraints(tmp_path: Path):
    w = numpy_helper.from_array(np.zeros((4, 1, 3, 3), dtype=np.float32), name="w")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    idx = helper.make_tensor_value_info("idx", TensorProto.INT64, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c1"], name="dw_conv", group=4, kernel_shape=[3, 3]),
        helper.make_node("Sub", ["c1", "c1"], ["s1"], name="sub1"),
        helper.make_node("Gelu", ["s1"], ["g1"], name="gelu1"),
        helper.make_node("Gather", ["g1", "idx"], ["y"], name="gather1"),
    ]
    path = _save_model(tmp_path, "unsupported_mix", nodes, [x, idx], [y], inits=[w])
    ir = parse_onnx_file(path, run_shape_inference=False)
    rep = check_graph(ir, engine="folded")

    assert not rep.ok
    by_op = {r.op: r.status for r in rep.op_rows}
    assert by_op["Sub"] == OpStatus.OPS_ONLY
    assert by_op["Gelu"] == OpStatus.UNSUPPORTED
    assert by_op["Gather"] == OpStatus.UNSUPPORTED
    assert any("group=4" in e for e in rep.errors)
