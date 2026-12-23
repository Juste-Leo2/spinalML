# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Tests for the ONNX -> SpinalML IR bridge, checker, DagGraph codegen, and ORT parity."""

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
    calibrate_onnx_activations,
    canonicalize_graph,
    check_graph,
    compute_catalog_coverage,
    format_report_text,
    generate_model_scala,
    quantize_layers_i8,
    write_folded_params_raw,
)
from spinalml_cli.onnx_bridge.parser import (  # noqa: E402
    extract_onnx_weights,
    get_onnx_catalog,
    parse_onnx_file,
)

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def _save_model(tmp_path: Path, name: str, nodes, inputs, outputs, inits=()):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / f"{name}.onnx"
    onnx.save(model, str(path))
    return path


def _ort_run(path: Path, inputs: dict) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, inputs)[0]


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
    # True ONNX NCHW channel concatenation uses axis=1 (maps to SpinalML NHWC axis=-1)
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], name="conv_a", kernel_shape=[1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu_a"),
        helper.make_node("Conv", ["x", "w2"], ["c2"], name="conv_b", kernel_shape=[1, 1]),
        helper.make_node("Dropout", ["c2"], ["d2"], name="drop_b"),
        helper.make_node("Concat", ["r1", "d2"], ["y"], name="cat_ch", axis=1),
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

    cg = generate_model_scala(loaded, weights=extract_onnx_weights(path))
    assert "DagGraph(inputShape)" in cg.scala_code
    assert ".concat(" in cg.scala_code
    assert "axis = -1" in cg.scala_code
    assert cg.input_shape == [4, 4, 3]
    assert cg.output_shape == [4, 4, 8]
    # Dropout was folded away -> 4 real layers (conv, relu, conv, concat)
    assert cg.layer_count == 4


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


def test_mlp_residual_codegen_matches_ort_numeric(tmp_path: Path):
    rng = np.random.default_rng(7)
    w1 = rng.normal(size=(8, 4)).astype(np.float32)
    b1 = rng.normal(size=(8,)).astype(np.float32)
    w2 = rng.normal(size=(8, 8)).astype(np.float32)
    b2 = rng.normal(size=(8,)).astype(np.float32)

    x_val = rng.normal(size=(1, 4)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes = [
        helper.make_node("Gemm", ["x", "w1", "b1"], ["h1"], transB=1),
        helper.make_node("Relu", ["h1"], ["r1"]),
        helper.make_node("Gemm", ["r1", "w2", "b2"], ["h2"], transB=1),
        helper.make_node("Add", ["r1", "h2"], ["y"]),
    ]
    path = _save_model(
        tmp_path,
        "mlp_res",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b2, "b2"),
        ],
    )
    ort_out = _ort_run(path, {"x": x_val})

    ir = parse_onnx_file(path)
    assert check_graph(ir, engine="folded").ok
    cg = generate_model_scala(ir, weights=extract_onnx_weights(path))
    assert " + " in cg.scala_code
    assert cg.layer_count == 4

    # Replay using SpinalML-layout weights exported by codegen
    r1 = np.maximum(x_val @ cg.layer_weights[0]["w"].T + cg.layer_weights[0]["b"], 0.0)
    h2 = r1 @ cg.layer_weights[2]["w"].T + cg.layer_weights[2]["b"]
    spinal_out = r1 + h2
    assert np.max(np.abs(ort_out - spinal_out)) < 1e-5


def test_cnn_pool_flatten_linear_weight_layout_matches_ort(tmp_path: Path):
    """Verifies NCHW->HWC Conv2D + CHW->HWC Flatten permutation folded into Linear matches ORT."""
    rng = np.random.default_rng(19)
    wc = rng.normal(size=(3, 2, 3, 3)).astype(np.float32)  # [O, I, kH, kW]
    bc = rng.normal(size=(3,)).astype(np.float32)
    # Input [1, 2, 6, 6] -> Conv(3x3) [1, 3, 4, 4] -> MaxPool(2x2, s=2) [1, 3, 2, 2] -> Flatten [1, 12]
    wf = rng.normal(size=(5, 12)).astype(np.float32)
    bf = rng.normal(size=(5,)).astype(np.float32)
    x_nchw = rng.normal(size=(1, 2, 6, 6)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 6, 6])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])
    nodes = [
        helper.make_node("Conv", ["x", "wc", "bc"], ["c1"], kernel_shape=[3, 3]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p1"], ["f1"], axis=1),
        helper.make_node("Gemm", ["f1", "wf", "bf"], ["y"], transB=1),
    ]
    path = _save_model(
        tmp_path,
        "cnn_flat",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(wc, "wc"),
            numpy_helper.from_array(bc, "bc"),
            numpy_helper.from_array(wf, "wf"),
            numpy_helper.from_array(bf, "bf"),
        ],
    )
    ort_out = _ort_run(path, {"x": x_nchw})

    ir = parse_onnx_file(path)
    assert check_graph(ir, engine="folded").ok
    cg = generate_model_scala(ir, weights=extract_onnx_weights(path))
    assert ".conv2d(outChannels = 3, kernelSize = 3)" in cg.scala_code
    assert ".maxPool2d(poolSize = 2, stride = 2)" in cg.scala_code
    assert ".flatten()" in cg.scala_code
    assert ".linear(outFeatures = 5)" in cg.scala_code

    # Replay in SpinalML HWC layout using codegen's exported weights
    x_hwc = np.transpose(x_nchw[0], (1, 2, 0))  # [6, 6, 2]
    w_hwc = cg.layer_weights[0]["w"]             # [3, 3, 3, 2]
    b_c = cg.layer_weights[0]["b"]
    c_out = np.zeros((4, 4, 3), dtype=np.float32)
    for hy in range(4):
        for hx in range(4):
            patch = x_hwc[hy:hy + 3, hx:hx + 3, :]
            for oc in range(3):
                c_out[hy, hx, oc] = np.sum(patch * w_hwc[oc]) + b_c[oc]
    r_out = np.maximum(c_out, 0.0)
    p_out = np.zeros((2, 2, 3), dtype=np.float32)
    for py in range(2):
        for px in range(2):
            p_out[py, px] = r_out[py * 2:py * 2 + 2, px * 2:px * 2 + 2].max(axis=(0, 1))
    flat_hwc = p_out.reshape(1, -1)
    spinal_out = flat_hwc @ cg.layer_weights[4]["w"].T + cg.layer_weights[4]["b"]
    assert np.max(np.abs(ort_out - spinal_out)) < 1e-5


def test_ptq_i8_and_flat_params_raw_roundtrip(tmp_path: Path):
    import json

    rng = np.random.default_rng(42)
    layer_weights = {
        0: {"w": rng.normal(scale=0.5, size=(3, 3, 3, 2)).astype(np.float32), "b": rng.normal(size=(3,)).astype(np.float32)},
        4: {"w": rng.normal(scale=0.3, size=(5, 12)).astype(np.float32), "b": rng.normal(size=(5,)).astype(np.float32)},
    }
    q = quantize_layers_i8(layer_weights, input_scale=1.0 / 32.0)
    assert set(q.keys()) == {0, 4}
    for entry in q.values():
        assert 0 <= entry.shift <= 63
        assert np.all(entry.scale_muls_int32 >= 0)
        assert np.all(entry.scale_muls_int32 < (1 << 17))
        assert np.all(entry.weights_int8 >= -127)
        assert np.all(entry.weights_int8 <= 127)

    p_json, p_raw = write_folded_params_raw(
        out_dir=tmp_path,
        stem="smoke",
        input_shape=[6, 6, 2],
        output_shape=[5],
        quantized=q,
        input_scale=1.0 / 32.0,
        output_scale=q[4].out_scale,
    )
    meta = json.loads(p_json.read_text(encoding="utf-8"))
    raw = p_raw.read_bytes()
    assert meta["format"] == "spinalml-params/v1"
    assert len(meta["layers"]) == 2
    for lm in meta["layers"]:
        assert lm["w_off"] % 4 == 0 and lm["b_off"] % 4 == 0 and lm["m_off"] % 4 == 0
        w_rt = np.frombuffer(raw, dtype="<i1", count=lm["w_len"], offset=lm["w_off"])
        b_rt = np.frombuffer(raw, dtype="<i4", count=lm["b_len"], offset=lm["b_off"])
        m_rt = np.frombuffer(raw, dtype="<i4", count=lm["m_len"], offset=lm["m_off"])
        orig = q[lm["layer_idx"]]
        assert np.array_equal(w_rt, orig.weights_int8)
        assert np.array_equal(b_rt, orig.biases_int32)
        assert np.array_equal(m_rt, orig.scale_muls_int32)


def test_canonicalize_mnist12_and_ort_parity(tmp_path: Path):
    """Validates all 4 canonicalization rules against ORT on a CNTK-style CNN and on real mnist-12.onnx."""
    rng = np.random.default_rng(123)
    w_conv = rng.normal(scale=0.3, size=(2, 1, 3, 3)).astype(np.float32)
    b_conv = rng.normal(scale=0.2, size=(2, 1, 1)).astype(np.float32)
    # After 4x4 -> Conv3x3 valid -> [1,2,2,2] -> Reshape [1,8] -> MatMul with Reshape([2,2,2,3], [8,3]) + Add([1,3])
    w_fc_4d = rng.normal(scale=0.3, size=(2, 2, 2, 3)).astype(np.float32)
    b_fc = rng.normal(scale=0.2, size=(1, 3)).astype(np.float32)
    x_val = rng.normal(size=(1, 1, 4, 4)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    nodes = [
        helper.make_node("Conv", ["x", "wc"], ["c0"], kernel_shape=[3, 3]),
        helper.make_node("Add", ["c0", "bc"], ["c1"]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Reshape", ["r1", "sh_flat"], ["f1"]),
        helper.make_node("Reshape", ["wfc4d", "sh_wfc"], ["wfc2d"]),
        helper.make_node("MatMul", ["f1", "wfc2d"], ["m1"]),
        helper.make_node("Add", ["m1", "bfc"], ["y"]),
    ]
    path = _save_model(
        tmp_path,
        "cntk_style",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_conv, "wc"),
            numpy_helper.from_array(b_conv, "bc"),
            numpy_helper.from_array(np.array([1, 8], dtype=np.int64), "sh_flat"),
            numpy_helper.from_array(w_fc_4d, "wfc4d"),
            numpy_helper.from_array(np.array([8, 3], dtype=np.int64), "sh_wfc"),
            numpy_helper.from_array(b_fc, "bfc"),
        ],
    )
    ort_out = _ort_run(path, {"x": x_val})

    ir = parse_onnx_file(path)
    weights = extract_onnx_weights(path)
    res = canonicalize_graph(ir, weights=weights)
    assert len(res.applied) == 4
    assert [n.op for n in ir.nodes] == ["Conv", "Relu", "Flatten", "Gemm"]
    assert check_graph(ir, engine="folded").ok

    # Replay through codegen's exported HWC weights and verify exact ORT parity
    cg = generate_model_scala(ir, weights=weights)
    x_hwc = np.transpose(x_val[0], (1, 2, 0))
    c_out = np.zeros((2, 2, 2), dtype=np.float32)
    for hy in range(2):
        for hx in range(2):
            for oc in range(2):
                c_out[hy, hx, oc] = np.sum(x_hwc[hy:hy + 3, hx:hx + 3, :] * cg.layer_weights[0]["w"][oc]) + cg.layer_weights[0]["b"][oc]
    flat_hwc = np.maximum(c_out, 0.0).reshape(1, -1)
    spinal_out = flat_hwc @ cg.layer_weights[3]["w"].T + cg.layer_weights[3]["b"]
    assert np.max(np.abs(ort_out - spinal_out)) < 1e-5

    # Real examples/Mnist-12/mnist-12.onnx check
    mnist_path = Path(__file__).resolve().parents[2] / "examples" / "Mnist-12" / "mnist-12.onnx"
    if mnist_path.exists():
        mg = parse_onnx_file(mnist_path)
        mw = extract_onnx_weights(mnist_path)
        mres = canonicalize_graph(mg, weights=mw)
        # 1 const_fold_reshape + 1 reshape_to_flatten + 2 fuse_conv_bias_add + 1 fuse_matmul_bias_add + 2 normalize_conv_auto_pad
        assert len(mres.applied) == 7
        assert [n.op for n in mg.nodes] == ["Conv", "Relu", "MaxPool", "Conv", "Relu", "MaxPool", "Flatten", "Gemm"]
        mrep = check_graph(mg, engine="folded")
        assert mrep.ok, format_report_text(mrep)
        assert not mrep.warnings, mrep.warnings
        # Dataflow must explicitly reject padded Conv2D
        assert not check_graph(mg, engine="dataflow").ok
        mcg = generate_model_scala(mg, weights=mw)
        assert "padding = 2" in mcg.scala_code
        assert mcg.input_shape == [28, 28, 1]
        assert mcg.output_shape == [10]
        assert mcg.layer_count == 8
        assert set(mcg.layer_output_tensors.keys()) == {0, 3, 7}

        # Verify ORT activation calibration produces tighter scales than blind L1 bound
        calib_npy = tmp_path / "mnist_calib.npy"
        np.save(calib_npy, np.random.default_rng(0).uniform(0.0, 1.0, size=(8, 1, 28, 28)).astype(np.float32))
        cal_in, cal_outs = calibrate_onnx_activations(mnist_path, calib_npy, mcg.layer_output_tensors)
        q_blind = quantize_layers_i8(mcg.layer_weights, input_scale=cal_in)
        q_calib = quantize_layers_i8(mcg.layer_weights, input_scale=cal_in, output_scales=cal_outs)
        assert 0.0 < cal_in < 1.0
        assert q_calib[7].out_scale < q_blind[7].out_scale
        for entry in q_calib.values():
            assert 0 <= entry.shift <= 63
            assert np.all(entry.scale_muls_int32 < (1 << 17))


def test_canonicalize_qdq_constant_dequantize(tmp_path: Path):
    """Folds static per-channel weight/bias DequantizeLinear nodes so QDQ graphs lower to Model.scala."""
    w_q = np.array([[[[10, -20], [5, 15]]], [[[-8, 12], [6, -4]]]], dtype=np.int8)
    w_scale = np.array([0.05, 0.1], dtype=np.float32)
    w_zp = np.array([0, 0], dtype=np.int8)
    b_q = np.array([100, -50], dtype=np.int32)
    b_scale = np.array([0.01, 0.02], dtype=np.float32)
    b_zp = np.array([0, 0], dtype=np.int32)
    x_val = np.random.default_rng(7).normal(size=(1, 1, 4, 4)).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 3, 3])
    nodes = [
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["w_f"], axis=0),
        helper.make_node("DequantizeLinear", ["b_q", "b_s", "b_zp"], ["b_f"], axis=0),
        helper.make_node("Conv", ["x", "w_f", "b_f"], ["c_out"], kernel_shape=[2, 2]),
        helper.make_node("QuantizeLinear", ["c_out", "act_s", "act_zp"], ["c_q"]),
        helper.make_node("DequantizeLinear", ["c_q", "act_s", "act_zp"], ["y"]),
    ]
    path = _save_model(
        tmp_path,
        "qdq_conv",
        nodes,
        [x],
        [y],
        inits=[
            numpy_helper.from_array(w_q, "w_q"),
            numpy_helper.from_array(w_scale, "w_s"),
            numpy_helper.from_array(w_zp, "w_zp"),
            numpy_helper.from_array(b_q, "b_q"),
            numpy_helper.from_array(b_scale, "b_s"),
            numpy_helper.from_array(b_zp, "b_zp"),
            numpy_helper.from_array(np.array(0.05, dtype=np.float32), "act_s"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "act_zp"),
        ],
    )

    ir = parse_onnx_file(path)
    weights = extract_onnx_weights(path)
    res = canonicalize_graph(ir, weights=weights)
    assert sum("const_fold_dequantize" in m for m in res.applied) == 2
    assert [n.op for n in ir.nodes] == ["Conv", "QuantizeLinear", "DequantizeLinear"]
    assert check_graph(ir, engine="folded").ok

    cg = generate_model_scala(ir, weights=weights)
    assert "conv2d" in cg.scala_code
    expected_w0 = w_q.astype(np.float32)[0] * w_scale[0]
    got_w0 = np.transpose(cg.layer_weights[0]["w"][0], (2, 0, 1))
    assert np.allclose(got_w0, expected_w0, atol=1e-6)
    assert np.allclose(cg.layer_weights[0]["b"], b_q.astype(np.float32) * b_scale, atol=1e-6)
    assert _ort_run(path, {"x": x_val}).shape == (1, 2, 3, 3)


