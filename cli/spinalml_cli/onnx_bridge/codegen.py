# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Code generator from validated SpinalIrGraph (+ optional weights) to Scala DagGraph.

Converts ONNX NCHW/NCL conventions into SpinalML HWC/LC/flat conventions:
- Input [1, C, H, W] -> Seq(H, W, C); [1, C, L] -> Seq(L, C); [1, K] -> Seq(K)
- Conv2D weights [O, I, kH, kW] -> [O, kH, kW, I]
- Conv1D weights [O, I, kL] -> [O, kL, I]
- Gemm/MatMul weights transposed to [O, I]
- Flatten after NCHW/NCL tracks the spatial permutation and folds it directly into
  the downstream Linear/Gemm weight matrix (zero extra hardware cost, exact vs ORT).
- Concat on ONNX channel axis (axis=1 for rank 3/4) lowers to SpinalML axis=-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from .ir import SpinalIrGraph, SpinalIrNode


@dataclass
class CodegenResult:
    scala_code: str
    input_shape: List[int]
    output_shape: List[int]
    layer_count: int
    # {layer_idx: {"w": array, "b": array, ...}} when weights dict was supplied
    layer_weights: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # {layer_idx: onnx_output_tensor_name} for ORT activation calibration (--calib)
    layer_output_tensors: Dict[int, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _sanitize_ident(raw: str, fallback: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    if not s or s[0].isdigit():
        s = fallback
    return s


def _onnx_to_spinal_shape(shape: List[int]) -> List[int]:
    """Convert ONNX NCHW/NCL/NK (dropping leading batch=1) into SpinalML HWC/LC/K."""
    if not shape:
        return []
    dims = list(shape)
    if len(dims) >= 2 and dims[0] == 1:
        dims = dims[1:]
    if len(dims) == 3:
        # [C, H, W] -> [H, W, C]
        return [dims[1], dims[2], dims[0]]
    if len(dims) == 2:
        # Ambiguous between [C, L] (1D conv) and [M, K] (2D linear): keep as-is;
        # callers inspecting Conv1D handle [C, L] -> [L, C].
        return dims
    return dims


def _dtype_ctor(dtype: str) -> str:
    d = dtype.strip().upper()
    if d in ("I8", "INT8"):
        return "I8()"
    if d in ("I16", "INT16"):
        return "I16()"
    if d in ("BF16", "BFLOAT16"):
        return "BF16()"
    if d in ("I4", "INT4"):
        return "I4()"
    return "I8()"


def _engine_ctor(engine: str) -> str:
    e = engine.strip().lower()
    if e in ("folded-fast", "fast"):
        return "EngineConfig.tang20kFast"
    if e in ("dataflow",):
        return "EngineConfig.dataflow"
    return "EngineConfig.tang20kCompact"


def generate_model_scala(
    ir: SpinalIrGraph,
    weights: Optional[Dict[str, Any]] = None,
    package_name: str = "imported",
    class_name: str = "Model",
    dtype: str = "I8",
    engine: str = "folded-compact",
) -> CodegenResult:
    """Emit a self-contained Scala Model using SpinalML's functional DagGraph API."""
    if len(ir.inputs) != 1:
        raise ValueError(f"Codegen expects exactly 1 graph input (got {len(ir.inputs)})")
    if len(ir.outputs) != 1:
        raise ValueError(f"Codegen expects exactly 1 graph output (got {len(ir.outputs)})")

    np_mod = None
    if weights is not None:
        import numpy as np  # type: ignore
        np_mod = np

    raw_in_shape = ir.inputs[0].shape
    is_ncl_model = len(raw_in_shape) == 3 and any(n.op in ("Conv", "MaxPool", "AveragePool") for n in ir.nodes)
    if is_ncl_model:
        # [N, C, L] -> [L, C]
        dims = raw_in_shape[1:] if raw_in_shape[0] == 1 else raw_in_shape
        input_shape = [dims[1], dims[0]]
    else:
        input_shape = _onnx_to_spinal_shape(raw_in_shape)

    init_names = {t.name for t in ir.initializers}
    env_var: Dict[str, str] = {ir.inputs[0].name: "x"}
    env_shape: Dict[str, List[int]] = {ir.inputs[0].name: list(input_shape)}
    # Track NCHW/NCL spatial shape for tensors emitted by Flatten so the next Linear/Gemm
    # permutes its input columns from [C, H, W] (ONNX) to [H, W, C] (SpinalML).
    pending_flat_chw: Dict[str, Tuple[int, ...]] = {}

    lines: List[str] = []
    warnings: List[str] = []
    layer_weights: Dict[int, Dict[str, Any]] = {}
    layer_output_tensors: Dict[int, str] = {}
    layer_idx = 0
    last_var = "x"

    def _new_var(node: SpinalIrNode) -> str:
        return f"n{node.id}_{_sanitize_ident(node.op.lower(), 'op')}"

    def _bind_passthrough(node: SpinalIrNode, src_name: str) -> None:
        env_var[node.outputs[0]] = env_var[src_name]
        env_shape[node.outputs[0]] = list(env_shape[src_name])
        if src_name in pending_flat_chw:
            pending_flat_chw[node.outputs[0]] = pending_flat_chw[src_name]

    def _emit_line(var_name: str, expr: str) -> None:
        nonlocal last_var
        lines.append(f"    val {var_name} = {expr}")
        last_var = var_name

    for node in ir.nodes:
        op = node.op
        if op in ("Identity", "Dropout"):
            _bind_passthrough(node, node.inputs[0])
            continue
        if op == "Constant":
            continue

        if op in ("QuantizeLinear", "DequantizeLinear"):
            warnings.append(f"{op} ({node.name or node.id}) treated as pass-through in structural Model.scala")
            _bind_passthrough(node, node.inputs[0])
            continue

        in0 = node.inputs[0]
        if in0 not in env_var:
            raise ValueError(f"Node {node.op} ({node.name or node.id}) references unknown tensor '{in0}'")
        in_var = env_var[in0]
        in_sh = env_shape[in0]
        out_name = node.outputs[0]
        v = _new_var(node)

        if op == "Conv":
            w_name = node.inputs[1]
            has_bias = len(node.inputs) >= 3 and bool(node.inputs[2])
            b_name = node.inputs[2] if has_bias else ""
            w_shape = ir.value_shapes.get(w_name, [])
            if len(w_shape) == 4:
                out_c, in_c, kh, kw = w_shape
                if kh != kw:
                    raise ValueError(f"Conv2D ({node.name}) requires square kernel, got ({kh}, {kw})")
                pads = node.attrs.get("pads", [0, 0, 0, 0])
                if len(pads) == 4:
                    p_top, p_left, p_bot, p_right = [int(v) for v in pads]
                else:
                    p_top = p_left = p_bot = p_right = 0
                if p_top == p_left == p_bot == p_right:
                    pad_arg = f", padding = {p_top}" if p_top != 0 else ""
                else:
                    pad_arg = f", pads = Some(({p_top}, {p_left}, {p_bot}, {p_right}))"
                strides = node.attrs.get("strides", [1, 1])
                if any(s != 1 for s in strides):
                    warnings.append(f"Conv2D ({node.name}) strides={strides} ignored (LayerSpec Conv2D uses stride=1)")
                bias_arg = "" if has_bias else ", hasBias = false"
                _emit_line(v, f"{in_var}.conv2d(outChannels = {out_c}, kernelSize = {kh}{bias_arg}{pad_arg})")
                out_sh = [in_sh[0] + p_top + p_bot - kh + 1, in_sh[1] + p_left + p_right - kw + 1, out_c]
                if weights is not None and np_mod is not None and w_name in weights:
                    w_hwc = np_mod.transpose(weights[w_name], (0, 2, 3, 1)).copy()
                    entry: Dict[str, Any] = {"w": w_hwc, "layout": "O_kH_kW_I"}
                    if has_bias and b_name in weights:
                        entry["b"] = weights[b_name].copy()
                    layer_weights[layer_idx] = entry
            elif len(w_shape) == 3:
                out_c, in_c, kl = w_shape
                bias_arg = "" if has_bias else ", hasBias = false"
                _emit_line(v, f"{in_var}.conv1d(outChannels = {out_c}, kernelSize = {kl}{bias_arg})")
                out_sh = [in_sh[0] - kl + 1, out_c]
                if weights is not None and np_mod is not None and w_name in weights:
                    w_lc = np_mod.transpose(weights[w_name], (0, 2, 1)).copy()
                    entry = {"w": w_lc, "layout": "O_kL_I"}
                    if has_bias and b_name in weights:
                        entry["b"] = weights[b_name].copy()
                    layer_weights[layer_idx] = entry
            else:
                raise ValueError(f"Conv ({node.name}) expects 3D or 4D weights, got {w_shape}")
            layer_output_tensors[layer_idx] = out_name
            layer_idx += 1

        elif op in ("Gemm", "MatMul"):
            w_name = node.inputs[1]
            if w_name not in init_names:
                raise ValueError(f"{op} ({node.name or node.id}) RHS '{w_name}' is not an initializer (activation MatMul unsupported)")
            has_bias = op == "Gemm" and len(node.inputs) >= 3 and bool(node.inputs[2])
            b_name = node.inputs[2] if has_bias else ""
            trans_b = int(node.attrs.get("transB", 0)) if op == "Gemm" else 0
            w_shape = ir.value_shapes.get(w_name, [])
            if len(w_shape) != 2:
                raise ValueError(f"{op} ({node.name}) expects 2D weight matrix, got {w_shape}")
            out_n = w_shape[0] if trans_b else w_shape[1]
            bias_arg = "" if has_bias else ", hasBias = false"
            _emit_line(v, f"{in_var}.linear(outFeatures = {out_n}{bias_arg})")
            out_sh = in_sh[:-1] + [out_n] if len(in_sh) > 1 else [out_n]

            if weights is not None and np_mod is not None and w_name in weights:
                w_mat = weights[w_name]
                if not trans_b:
                    w_mat = np_mod.transpose(w_mat, (1, 0))
                if in0 in pending_flat_chw:
                    chw = pending_flat_chw[in0]
                    if len(chw) == 3:
                        c, h, w = chw
                        # ONNX Flatten outputs [C, H, W]; SpinalML Flatten outputs [H, W, C].
                        w_mat = w_mat.reshape(out_n, c, h, w).transpose(0, 2, 3, 1).reshape(out_n, c * h * w)
                    elif len(chw) == 2:
                        c, l = chw
                        w_mat = w_mat.reshape(out_n, c, l).transpose(0, 2, 1).reshape(out_n, c * l)
                entry = {"w": w_mat.copy(), "layout": "O_I"}
                if has_bias and b_name in weights:
                    entry["b"] = weights[b_name].copy()
                layer_weights[layer_idx] = entry
            layer_output_tensors[layer_idx] = out_name
            layer_idx += 1

        elif op == "Relu":
            _emit_line(v, f"{in_var}.relu()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "LeakyRelu":
            _emit_line(v, f"{in_var}.leakyReLU()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Sigmoid":
            _emit_line(v, f"{in_var}.sigmoid()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Tanh":
            _emit_line(v, f"{in_var}.tanh()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Softmax":
            _emit_line(v, f"{in_var}.softmax()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op in ("MaxPool", "AveragePool"):
            ks = node.attrs.get("kernel_shape", [2, 2])
            st = node.attrs.get("strides", ks)
            if len(ks) == 2:
                fn = "maxPool2d" if op == "MaxPool" else "avgPool2d"
                _emit_line(v, f"{in_var}.{fn}(poolSize = {ks[0]}, stride = {st[0]})")
                out_sh = [
                    (in_sh[0] - ks[0]) // st[0] + 1,
                    (in_sh[1] - ks[1]) // st[1] + 1,
                    in_sh[2],
                ]
            elif len(ks) == 1:
                fn = "maxPool1d" if op == "MaxPool" else "avgPool1d"
                _emit_line(v, f"{in_var}.{fn}(poolSize = {ks[0]}, stride = {st[0]})")
                out_sh = [(in_sh[0] - ks[0]) // st[0] + 1, in_sh[1]]
            else:
                raise ValueError(f"{op} ({node.name}) supports 1D/2D only, got kernel_shape={ks}")
            layer_idx += 1

        elif op in ("GlobalAveragePool", "GlobalMaxPool"):
            fn = "avgPool2d" if op == "GlobalAveragePool" else "maxPool2d"
            if len(in_sh) == 3:
                _emit_line(v, f"{in_var}.{fn}(poolSize = {in_sh[0]}, stride = {in_sh[0]})")
                out_sh = [1, 1, in_sh[2]]
            elif len(in_sh) == 2:
                fn1 = "avgPool1d" if op == "GlobalAveragePool" else "maxPool1d"
                _emit_line(v, f"{in_var}.{fn1}(poolSize = {in_sh[0]}, stride = {in_sh[0]})")
                out_sh = [1, in_sh[1]]
            else:
                raise ValueError(f"{op} ({node.name}) unsupported input shape {in_sh}")
            layer_idx += 1

        elif op == "BatchNormalization":
            _emit_line(v, f"{in_var}.batchNorm1d()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "LayerNormalization":
            _emit_line(v, f"{in_var}.layerNorm1d()")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Flatten":
            _emit_line(v, f"{in_var}.flatten()")
            if len(in_sh) == 3:
                # HWC -> record CHW equivalent so next Linear permutes columns identically to ONNX
                pending_flat_chw[out_name] = (in_sh[2], in_sh[0], in_sh[1])
            elif len(in_sh) == 2 and is_ncl_model:
                pending_flat_chw[out_name] = (in_sh[1], in_sh[0])
            prod = 1
            for d in in_sh:
                prod *= d
            out_sh = [prod]
            layer_idx += 1

        elif op == "Cast":
            _emit_line(v, f"{in_var}.cast(targetType = {_dtype_ctor(dtype)})")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Add":
            in1 = node.inputs[1]
            if in1 not in env_var:
                raise ValueError(f"Add ({node.name or node.id}) references unknown tensor '{in1}'")
            _emit_line(v, f"{in_var} + {env_var[in1]}")
            out_sh = list(in_sh)
            layer_idx += 1

        elif op == "Concat":
            if len(node.inputs) != 2:
                raise ValueError(f"Concat ({node.name or node.id}) currently expects exactly 2 inputs (got {len(node.inputs)})")
            in1 = node.inputs[1]
            if in1 not in env_var:
                raise ValueError(f"Concat ({node.name or node.id}) references unknown tensor '{in1}'")
            raw_axis = int(node.attrs.get("axis", 0))
            onnx_in_sh = ir.value_shapes.get(in0, [])
            rank = len(onnx_in_sh)
            eff_axis = rank + raw_axis if (rank > 0 and raw_axis < 0) else raw_axis
            if (rank in (3, 4) and eff_axis == 1) or (rank == 2 and eff_axis == 1):
                scala_axis = -1
                out_sh = list(in_sh[:-1]) + [in_sh[-1] + env_shape[in1][-1]]
            elif eff_axis == 0:
                scala_axis = 0
                out_sh = [in_sh[0] + env_shape[in1][0]] + list(in_sh[1:])
            else:
                raise ValueError(f"Concat ({node.name or node.id}) unsupported axis={raw_axis} for shape {onnx_in_sh}")
            _emit_line(v, f"{in_var}.concat({env_var[in1]}, axis = {scala_axis})")
            layer_idx += 1

        else:
            raise ValueError(f"Codegen does not yet lower ONNX op '{op}' (node '{node.name or node.id}')")

        env_var[out_name] = v
        env_shape[out_name] = out_sh

    out_tensor_name = ir.outputs[0].name
    final_var = env_var.get(out_tensor_name, last_var)
    out_shape = env_shape.get(out_tensor_name, [])
    lines.append(f"    {final_var}")

    in_shape_scala = ", ".join(str(d) for d in input_shape)
    body = "\n".join(lines)
    scala_code = f"""// Auto-generated by spinalML ONNX bridge from '{ir.name}'
// Package: {package_name} | Engine: {engine} | Dtype: {dtype}

package {package_name}

import spinal.core._
import spinal.lib.bus.amba4.axi.Axi4Config
import spinalML.dtypes._
import spinalML.engine.EngineConfig
import spinalML.nn._

case class {class_name}(
  override val axiConfig: Axi4Config = Axi4Config(addressWidth = 32, dataWidth = 128, idWidth = 4),
  override val engineConfig: EngineConfig = {_engine_ctor(engine)}
) extends Accelerator(
  dataType = {_dtype_ctor(dtype)},
  inputShape = {class_name}.inputShape,
  modelGraph = Some({class_name}.graph),
  axiConfig = axiConfig,
  engineConfig = engineConfig
)

object {class_name} {{
  val inputShape: Seq[Int] = Seq({in_shape_scala})

  val graph: DagGraph = DagGraph(inputShape) {{ x =>
{body}
  }}

  val spec: Seq[LayerSpec] = graph.layers
}}
"""
    return CodegenResult(
        scala_code=scala_code,
        input_shape=input_shape,
        output_shape=out_shape,
        layer_count=layer_idx,
        layer_weights=layer_weights,
        layer_output_tensors=layer_output_tensors,
        warnings=warnings,
    )
