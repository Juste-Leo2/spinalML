# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Global contract tests keeping ops.py, canonicalize.py, checker.py, and codegen.py aligned."""

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from spinalml_cli.onnx_bridge import (  # noqa: E402
    CANONICALIZE_RULES,
    OP_REGISTRY,
    OpStatus,
    check_graph,
    quantize_layers_i8,
)
from spinalml_cli.onnx_bridge.codegen import _OP_HANDLERS, _UNARY_METHODS  # noqa: E402
from conftest import assert_pipeline_ok, load_and_canonicalize, save_model  # noqa: E402


_CODEGEN_PASSTHROUGH_OPS = {
    "Identity",
    "Dropout",
    "Constant",
    "QuantizeLinear",
    "DequantizeLinear",
}


def test_every_claimed_supported_op_has_a_handler():
    codegen_ops = set(_UNARY_METHODS) | set(_OP_HANDLERS) | _CODEGEN_PASSTHROUGH_OPS
    canonicalize_ops = {op for rule in CANONICALIZE_RULES for op in rule.source_ops}
    handled = codegen_ops | canonicalize_ops

    missing = []
    for (domain, op), mapping in OP_REGISTRY.items():
        if mapping.status in (OpStatus.DIRECT, OpStatus.FOLDED, OpStatus.DECOMPOSED):
            if op not in handled:
                missing.append(f"{domain}:{op} ({mapping.status.value})")

    assert missing == [], f"Ops claimed supported in ops.py with no handler: {missing}"


def test_checker_rejects_non_square_conv_and_pool(tmp_path: Path):
    w_rect = np.zeros((2, 1, 3, 1), dtype=np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y_c = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2, 4])
    p_conv = save_model(
        tmp_path,
        "rect_conv",
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 1])],
        [x],
        [y_c],
        inits=[numpy_helper.from_array(w_rect, "w")],
    )
    ir_c, _, _ = load_and_canonicalize(p_conv)
    assert not check_graph(ir_c, engine="folded").ok

    y_p = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 4])
    p_pool = save_model(
        tmp_path,
        "rect_pool",
        [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 1], strides=[2, 1])],
        [x],
        [y_p],
    )
    ir_p, _, _ = load_and_canonicalize(p_pool)
    assert not check_graph(ir_p, engine="folded").ok

    p_pad_pool = save_model(
        tmp_path,
        "pad_pool",
        [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1])],
        [x],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3, 3])],
    )
    ir_pp, _, _ = load_and_canonicalize(p_pad_pool)
    assert not check_graph(ir_pp, engine="folded").ok


    # Non-power-of-2 AvgPool2D and GlobalAveragePool2D are now supported via reciprocal multiply-shift / float inverse
    x13 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 13, 13])
    p_ap = save_model(
        tmp_path,
        "avgpool_non_pow2",
        [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[13, 13], strides=[13, 13])],
        [x13],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1, 1])],
    )
    rep_ap = check_graph(load_and_canonicalize(p_ap)[0], engine="folded")
    assert rep_ap.ok, rep_ap.errors

    p_gap = save_model(
        tmp_path,
        "gap_non_pow2",
        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
        [x13],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1, 1])],
    )
    rep_gap = check_graph(load_and_canonicalize(p_gap)[0], engine="folded")
    assert rep_gap.ok, rep_gap.errors

    # Strided Conv2D: supported on folded (uniform stride), rejected on dataflow and for asymmetric strides
    p_cs = save_model(
        tmp_path,
        "conv_stride2",
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], strides=[2, 2])],
        [x13],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 6, 6])],
        inits=[numpy_helper.from_array(np.zeros((2, 2, 3, 3), dtype=np.float32), "w")],
    )
    ir_cs, _, _ = load_and_canonicalize(p_cs)
    assert check_graph(ir_cs, engine="folded").ok
    rep_cs_df = check_graph(ir_cs, engine="dataflow")
    assert not rep_cs_df.ok and any("[ENGINE_LIMIT]" in e and "strides=" in e for e in rep_cs_df.errors)

    p_cs_asym = save_model(
        tmp_path,
        "conv_stride_asym",
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], strides=[2, 1])],
        [x13],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 6, 11])],
        inits=[numpy_helper.from_array(np.zeros((2, 2, 3, 3), dtype=np.float32), "w")],
    )
    rep_cs_asym = check_graph(load_and_canonicalize(p_cs_asym)[0], engine="folded")
    assert not rep_cs_asym.ok and any("[HW_CONSTRAINT]" in e and "equal H/W strides" in e for e in rep_cs_asym.errors)


def test_checker_rejects_unsupported_concat_add_flatten_matmul_and_batch(tmp_path: Path):
    x4 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 2, 2])
    # Concat with 3 inputs
    p_cat3 = save_model(
        tmp_path,
        "cat3",
        [helper.make_node("Concat", ["x", "x", "x"], ["y"], axis=1)],
        [x4],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6, 2, 2])],
    )
    assert not check_graph(load_and_canonicalize(p_cat3)[0], engine="folded").ok

    # Add with unfused initializer / broadcast
    p_add_b = save_model(
        tmp_path,
        "add_bcast",
        [helper.make_node("Add", ["x", "bias"], ["y"])],
        [x4],
        [x4],
        inits=[numpy_helper.from_array(np.ones((2, 1, 1), dtype=np.float32), "bias")],
    )
    assert not check_graph(load_and_canonicalize(p_add_b)[0], engine="folded").ok

    # Flatten with axis != 1
    p_flat = save_model(
        tmp_path,
        "flat_ax2",
        [helper.make_node("Flatten", ["x"], ["y"], axis=2)],
        [x4],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    assert not check_graph(load_and_canonicalize(p_flat)[0], engine="folded").ok

    # Activation x activation MatMul
    x2 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    p_mm = save_model(
        tmp_path,
        "mm_act",
        [helper.make_node("MatMul", ["x", "x"], ["y"])],
        [x2],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
    )
    assert not check_graph(load_and_canonicalize(p_mm, run_shape_inference=False)[0], engine="folded").ok

    # Batch != 1 (static and dynamic)
    for tag, batch_dim in [("b2", 2), ("bdyn", None)]:
        xb = helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch_dim, 4])
        yb = helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch_dim, 4])
        pb = save_model(tmp_path, f"batch_{tag}", [helper.make_node("Relu", ["x"], ["y"])], [xb], [yb])
        assert not check_graph(load_and_canonicalize(pb)[0], engine="folded").ok


def test_quantize_layers_i8_respects_dag_parents(tmp_path: Path):
    rng = np.random.default_rng(7)
    w_a = rng.normal(scale=0.5, size=(2, 1, 1, 1)).astype(np.float32)
    w_b = rng.normal(scale=2.0, size=(3, 1, 1, 1)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5, 2, 2])
    nodes = [
        helper.make_node("Conv", ["x", "wa"], ["a"], kernel_shape=[1, 1]),
        helper.make_node("Conv", ["x", "wb"], ["b"], kernel_shape=[1, 1]),
        helper.make_node("Concat", ["a", "b"], ["y"], axis=1),
    ]
    path = save_model(
        tmp_path,
        "dag_parents",
        nodes,
        [x],
        [y],
        inits=[numpy_helper.from_array(w_a, "wa"), numpy_helper.from_array(w_b, "wb")],
    )
    ir, weights, _ = load_and_canonicalize(path)
    cg = assert_pipeline_ok(ir, weights)

    # Both parallel branches feed directly from graph input (parent=None).
    assert cg.layer_parents == {0: None, 1: None}

    in_scale = 0.05
    q = quantize_layers_i8(cg.layer_weights, input_scale=in_scale, layer_parents=cg.layer_parents)
    assert q[0].in_scale == pytest.approx(in_scale)
    assert q[1].in_scale == pytest.approx(in_scale)
    # Without layer_parents, legacy sequential fallback chains layer 1 from layer 0.
    q_seq = quantize_layers_i8(cg.layer_weights, input_scale=in_scale)
    assert q_seq[1].in_scale == pytest.approx(q_seq[0].out_scale)


def test_codegen_memory_spec_conditional_on_ddr(tmp_path: Path):
    from spinalml_cli.onnx_bridge import generate_model_scala

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    path = save_model(
        tmp_path,
        "relu_ddr_mem",
        [helper.make_node("Relu", ["x"], ["y"])],
        [x],
        [y],
    )
    ir, weights, _ = load_and_canonicalize(path)

    cg_ddr = generate_model_scala(ir, weights=weights, has_ddr=True, spill_base=0x04000000)
    assert "MemorySpec(spillBase = Some(0x04000000L))" in cg_ddr.scala_code

    cg_custom = generate_model_scala(ir, weights=weights, has_ddr=True, spill_base=0x08000000)
    assert "MemorySpec(spillBase = Some(0x08000000L))" in cg_custom.scala_code

    cg_noddr = generate_model_scala(ir, weights=weights, has_ddr=False)
    assert "MemorySpec.default" in cg_noddr.scala_code
    assert "spillBase" not in cg_noddr.scala_code
