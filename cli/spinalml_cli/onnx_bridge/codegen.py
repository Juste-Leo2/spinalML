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
from typing import Any, Callable, Dict, List, Optional, Tuple

from .ir import SpinalIrGraph, SpinalIrNode


@dataclass
class CodegenResult:
    scala_code: str
    input_shape: List[int]
    output_shape: List[int]
    layer_count: int
    # {layer_idx: {"w": array, "b": array, ...}} when weights dict was supplied
    layer_weights: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # {layer_idx: onnx_output_tensor_name} for downstream inspection/debugging
    layer_output_tensors: Dict[int, str] = field(default_factory=dict)
    # {layer_idx: upstream weighted layer_idx or None for graph input}
    layer_parents: Dict[int, Optional[int]] = field(default_factory=dict)
    # {layer_idx: {"in_scale": float, "out_scale": float, "out_zp": int}} from QLinear* nodes
    layer_qparams: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class _CodegenState:
    ir: SpinalIrGraph
    weights: Optional[Dict[str, Any]]
    np_mod: Any
    dtype: str
    is_ncl_model: bool
    init_names: set
    env_var: Dict[str, str]
    env_shape: Dict[str, List[int]]
    pending_flat_chw: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    env_parent_layer: Dict[str, Optional[int]] = field(default_factory=dict)
    lines: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    layer_weights: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    layer_output_tensors: Dict[int, str] = field(default_factory=dict)
    layer_parents: Dict[int, Optional[int]] = field(default_factory=dict)
    layer_qparams: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    layer_idx: int = 0
    last_var: str = "x"

    def emit(self, var_name: str, expr: str) -> None:
        self.lines.append(f"    val {var_name} = {expr}")
        self.last_var = var_name


_DTYPE_CTORS = {
    "I8": "I8()",
    "INT8": "I8()",
    "I16": "I16()",
    "INT16": "I16()",
    "BF16": "BF16()",
    "BFLOAT16": "BF16()",
    "I4": "I4()",
    "INT4": "I4()",
}

_ENGINE_CTORS = {
    "folded-fast": "EngineConfig.GemmFolded.tang20kFast",
    "fast": "EngineConfig.GemmFolded.tang20kFast",
    "dataflow": "EngineConfig.dataflow",
}

_UNARY_METHODS = {
    "Relu": "relu",
    "LeakyRelu": "leakyReLU",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "Softmax": "softmax",
    "BatchNormalization": "batchNorm1d",
    "LayerNormalization": "layerNorm1d",
}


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
        return [dims[1], dims[2], dims[0]]
    return dims


def _dtype_ctor(dtype: str) -> str:
    return _DTYPE_CTORS.get(dtype.strip().upper(), "I8()")


def _engine_ctor(engine: str) -> str:
    return _ENGINE_CTORS.get(engine.strip().lower(), "EngineConfig.GemmFolded.tang20kCompact")


def _record_weight_entry(
    state: _CodegenState,
    w_name: str,
    b_name: str,
    has_bias: bool,
    layout: str,
    transform: Callable[[Any], Any],
) -> None:
    if state.weights is None or state.np_mod is None or w_name not in state.weights:
        return
    entry: Dict[str, Any] = {"w": transform(state.weights[w_name]).copy(), "layout": layout}
    if has_bias and b_name in state.weights:
        entry["b"] = state.weights[b_name].copy()
    state.layer_weights[state.layer_idx] = entry


def _conv2d_pad_args(node: SpinalIrNode) -> Tuple[int, int, int, int, str]:
    pads = node.attrs.get("pads", [0, 0, 0, 0])
    if len(pads) == 4:
        p_top, p_left, p_bot, p_right = [int(p) for p in pads]
    else:
        p_top = p_left = p_bot = p_right = 0
    if p_top == p_left == p_bot == p_right:
        pad_arg = f", padding = {p_top}" if p_top != 0 else ""
    else:
        pad_arg = f", pads = Some(({p_top}, {p_left}, {p_bot}, {p_right}))"
    return p_top, p_left, p_bot, p_right, pad_arg


def _lower_conv(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    w_name = node.inputs[1]
    has_bias = len(node.inputs) >= 3 and bool(node.inputs[2])
    b_name = node.inputs[2] if has_bias else ""
    bias_arg = "" if has_bias else ", hasBias = false"
    w_shape = state.ir.value_shapes.get(w_name, [])

    if len(w_shape) == 4:
        out_c, _, kh, kw = w_shape
        if kh != kw:
            raise ValueError(f"Conv2D ({node.name}) requires square kernel, got ({kh}, {kw})")
        p_top, p_left, p_bot, p_right, pad_arg = _conv2d_pad_args(node)
        strides = [int(s) for s in node.attrs.get("strides", [1, 1])]
        sh = strides[0] if len(strides) >= 1 else 1
        sw = strides[1] if len(strides) >= 2 else sh
        if sh != sw or sh < 1:
            raise ValueError(f"Conv2D ({node.name}) requires uniform stride >= 1, got strides={strides}")
        stride_arg = f", stride = {sh}" if sh != 1 else ""
        state.emit(v, f"{in_var}.conv2d(outChannels = {out_c}, kernelSize = {kh}{bias_arg}{pad_arg}{stride_arg})")
        out_sh = [(in_sh[0] + p_top + p_bot - kh) // sh + 1, (in_sh[1] + p_left + p_right - kw) // sw + 1, out_c]
        _record_weight_entry(
            state, w_name, b_name, has_bias, "O_kH_kW_I",
            lambda w: state.np_mod.transpose(w, (0, 2, 3, 1)),
        )
    elif len(w_shape) == 3:
        out_c, _, kl = w_shape
        strides = [int(s) for s in node.attrs.get("strides", [1])]
        sl = strides[0] if len(strides) >= 1 else 1
        if sl < 1:
            raise ValueError(f"Conv1D ({node.name}) requires stride >= 1, got strides={strides}")
        stride_arg = f", stride = {sl}" if sl != 1 else ""
        state.emit(v, f"{in_var}.conv1d(outChannels = {out_c}, kernelSize = {kl}{bias_arg}{stride_arg})")
        out_sh = [(in_sh[0] - kl) // sl + 1, out_c]
        _record_weight_entry(
            state, w_name, b_name, has_bias, "O_kL_I",
            lambda w: state.np_mod.transpose(w, (0, 2, 1)),
        )
    else:
        raise ValueError(f"Conv ({node.name}) expects 3D or 4D weights, got {w_shape}")

    if "_qparams" in node.attrs:
        state.layer_qparams[state.layer_idx] = dict(node.attrs["_qparams"])
    state.layer_parents[state.layer_idx] = state.env_parent_layer.get(in0)
    state.layer_output_tensors[state.layer_idx] = node.outputs[0]
    state.env_parent_layer[node.outputs[0]] = state.layer_idx
    state.layer_idx += 1
    return out_sh


def _permute_flat_weights(w_mat: Any, out_n: int, chw: Tuple[int, ...]) -> Any:
    if len(chw) == 3:
        c, h, w = chw
        return w_mat.reshape(out_n, c, h, w).transpose(0, 2, 3, 1).reshape(out_n, c * h * w)
    if len(chw) == 2:
        c, length = chw
        return w_mat.reshape(out_n, c, length).transpose(0, 2, 1).reshape(out_n, c * length)
    return w_mat


def _lower_linear(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    op = node.op
    w_name = node.inputs[1]
    if w_name not in state.init_names:
        raise ValueError(f"{op} ({node.name or node.id}) RHS '{w_name}' is not an initializer (activation MatMul unsupported)")
    has_bias = op == "Gemm" and len(node.inputs) >= 3 and bool(node.inputs[2])
    b_name = node.inputs[2] if has_bias else ""
    trans_b = int(node.attrs.get("transB", 0)) if op == "Gemm" else 0
    w_shape = state.ir.value_shapes.get(w_name, [])
    if len(w_shape) != 2:
        raise ValueError(f"{op} ({node.name}) expects 2D weight matrix, got {w_shape}")

    out_n = w_shape[0] if trans_b else w_shape[1]
    bias_arg = "" if has_bias else ", hasBias = false"
    state.emit(v, f"{in_var}.linear(outFeatures = {out_n}{bias_arg})")
    out_sh = in_sh[:-1] + [out_n] if len(in_sh) > 1 else [out_n]

    def _xform(w: Any) -> Any:
        w_mat = w if trans_b else state.np_mod.transpose(w, (1, 0))
        if in0 in state.pending_flat_chw:
            w_mat = _permute_flat_weights(w_mat, out_n, state.pending_flat_chw[in0])
        return w_mat

    _record_weight_entry(state, w_name, b_name, has_bias, "O_I", _xform)
    if "_qparams" in node.attrs:
        state.layer_qparams[state.layer_idx] = dict(node.attrs["_qparams"])
    state.layer_parents[state.layer_idx] = state.env_parent_layer.get(in0)
    state.layer_output_tensors[state.layer_idx] = node.outputs[0]
    state.env_parent_layer[node.outputs[0]] = state.layer_idx
    state.layer_idx += 1
    return out_sh


def _lower_pool(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    ks = node.attrs.get("kernel_shape", [2, 2])
    st = node.attrs.get("strides", ks)
    is_max = node.op == "MaxPool"
    if len(ks) == 2:
        fn = "maxPool2d" if is_max else "avgPool2d"
        state.emit(v, f"{in_var}.{fn}(poolSize = {ks[0]}, stride = {st[0]})")
        out_sh = [(in_sh[0] - ks[0]) // st[0] + 1, (in_sh[1] - ks[1]) // st[1] + 1, in_sh[2]]
    elif len(ks) == 1:
        fn = "maxPool1d" if is_max else "avgPool1d"
        state.emit(v, f"{in_var}.{fn}(poolSize = {ks[0]}, stride = {st[0]})")
        out_sh = [(in_sh[0] - ks[0]) // st[0] + 1, in_sh[1]]
    else:
        raise ValueError(f"{node.op} ({node.name}) supports 1D/2D only, got kernel_shape={ks}")
    state.layer_idx += 1
    return out_sh


def _lower_global_pool(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    is_avg = node.op == "GlobalAveragePool"
    if len(in_sh) == 3:
        fn = "avgPool2d" if is_avg else "maxPool2d"
        state.emit(v, f"{in_var}.{fn}(poolSize = {in_sh[0]}, stride = {in_sh[0]})")
        out_sh = [1, 1, in_sh[2]]
    elif len(in_sh) == 2:
        fn = "avgPool1d" if is_avg else "maxPool1d"
        state.emit(v, f"{in_var}.{fn}(poolSize = {in_sh[0]}, stride = {in_sh[0]})")
        out_sh = [1, in_sh[1]]
    else:
        raise ValueError(f"{node.op} ({node.name}) unsupported input shape {in_sh}")
    state.layer_idx += 1
    return out_sh


def _lower_flatten(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    state.emit(v, f"{in_var}.flatten()")
    if len(in_sh) == 3:
        state.pending_flat_chw[node.outputs[0]] = (in_sh[2], in_sh[0], in_sh[1])
    elif len(in_sh) == 2 and state.is_ncl_model:
        state.pending_flat_chw[node.outputs[0]] = (in_sh[1], in_sh[0])
    prod = 1
    for d in in_sh:
        prod *= d
    state.layer_idx += 1
    return [prod]


def _lower_cast(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    state.emit(v, f"{in_var}.cast(targetType = {_dtype_ctor(state.dtype)})")
    state.layer_idx += 1
    return list(in_sh)


def _lower_add(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    in1 = node.inputs[1]
    if in1 not in state.env_var:
        raise ValueError(f"Add ({node.name or node.id}) references unknown tensor '{in1}'")
    state.emit(v, f"{in_var} + {state.env_var[in1]}")
    state.layer_idx += 1
    return list(in_sh)


def _lower_concat(state: _CodegenState, node: SpinalIrNode, in0: str, in_var: str, in_sh: List[int], v: str) -> List[int]:
    if len(node.inputs) != 2:
        raise ValueError(f"Concat ({node.name or node.id}) currently expects exactly 2 inputs (got {len(node.inputs)})")
    in1 = node.inputs[1]
    if in1 not in state.env_var:
        raise ValueError(f"Concat ({node.name or node.id}) references unknown tensor '{in1}'")
    raw_axis = int(node.attrs.get("axis", 0))
    onnx_in_sh = state.ir.value_shapes.get(in0, [])
    rank = len(onnx_in_sh)
    eff_axis = rank + raw_axis if (rank > 0 and raw_axis < 0) else raw_axis
    if rank in (2, 3, 4) and eff_axis == 1:
        scala_axis = -1
        out_sh = list(in_sh[:-1]) + [in_sh[-1] + state.env_shape[in1][-1]]
    elif eff_axis == 0:
        scala_axis = 0
        out_sh = [in_sh[0] + state.env_shape[in1][0]] + list(in_sh[1:])
    else:
        raise ValueError(f"Concat ({node.name or node.id}) unsupported axis={raw_axis} for shape {onnx_in_sh}")
    state.emit(v, f"{in_var}.concat({state.env_var[in1]}, axis = {scala_axis})")
    state.layer_idx += 1
    return out_sh


_OP_HANDLERS: Dict[str, Callable[..., List[int]]] = {
    "Conv": _lower_conv,
    "Gemm": _lower_linear,
    "MatMul": _lower_linear,
    "MaxPool": _lower_pool,
    "AveragePool": _lower_pool,
    "GlobalAveragePool": _lower_global_pool,
    "GlobalMaxPool": _lower_global_pool,
    "Flatten": _lower_flatten,
    "Cast": _lower_cast,
    "Add": _lower_add,
    "Concat": _lower_concat,
}


def _bind_passthrough(state: _CodegenState, node: SpinalIrNode, src_name: str) -> None:
    out_name = node.outputs[0]
    state.env_var[out_name] = state.env_var[src_name]
    state.env_shape[out_name] = list(state.env_shape[src_name])
    state.env_parent_layer[out_name] = state.env_parent_layer.get(src_name)
    if src_name in state.pending_flat_chw:
        state.pending_flat_chw[out_name] = state.pending_flat_chw[src_name]


def _lower_node(state: _CodegenState, node: SpinalIrNode) -> None:
    op = node.op
    if op in ("Identity", "Dropout"):
        _bind_passthrough(state, node, node.inputs[0])
        return
    if op == "Constant":
        return
    if op in ("QuantizeLinear", "DequantizeLinear"):
        if not node.attrs.get("_qdq_absorbed"):
            reason = node.attrs.get("_qdq_warn_reason") or "treated as pass-through in structural Model.scala"
            state.warnings.append(f"{op} ({node.name or node.id}) {reason}")
        _bind_passthrough(state, node, node.inputs[0])
        return

    in0 = node.inputs[0]
    if in0 not in state.env_var:
        raise ValueError(f"Node {op} ({node.name or node.id}) references unknown tensor '{in0}'")
    in_var = state.env_var[in0]
    in_sh = state.env_shape[in0]
    v = f"n{node.id}_{_sanitize_ident(op.lower(), 'op')}"

    if op in _UNARY_METHODS:
        state.emit(v, f"{in_var}.{_UNARY_METHODS[op]}()")
        out_sh = list(in_sh)
        state.layer_idx += 1
    elif op in _OP_HANDLERS:
        out_sh = _OP_HANDLERS[op](state, node, in0, in_var, in_sh, v)
    else:
        raise ValueError(f"Codegen does not yet lower ONNX op '{op}' (node '{node.name or node.id}')")

    out_name = node.outputs[0]
    state.env_var[out_name] = v
    state.env_shape[out_name] = out_sh
    if out_name not in state.env_parent_layer:
        state.env_parent_layer[out_name] = state.env_parent_layer.get(in0)


def generate_model_scala(
    ir: SpinalIrGraph,
    weights: Optional[Dict[str, Any]] = None,
    package_name: str = "imported",
    class_name: str = "Model",
    dtype: str = "I8",
    engine: str = "folded-compact",
    has_ddr: bool = True,
    spill_base: int = 0x04000000,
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
        dims = raw_in_shape[1:] if raw_in_shape[0] == 1 else raw_in_shape
        input_shape = [dims[1], dims[0]]
    else:
        input_shape = _onnx_to_spinal_shape(raw_in_shape)

    state = _CodegenState(
        ir=ir,
        weights=weights,
        np_mod=np_mod,
        dtype=dtype,
        is_ncl_model=is_ncl_model,
        init_names={t.name for t in ir.initializers},
        env_var={ir.inputs[0].name: "x"},
        env_shape={ir.inputs[0].name: list(input_shape)},
    )
    for node in ir.nodes:
        _lower_node(state, node)

    out_tensor_name = ir.outputs[0].name
    final_var = state.env_var.get(out_tensor_name, state.last_var)
    out_shape = state.env_shape.get(out_tensor_name, [])
    state.lines.append(f"    {final_var}")

    in_shape_scala = ", ".join(str(d) for d in input_shape)
    mem_ctor = f"MemorySpec(spillBase = Some(0x{spill_base:08X}L))" if has_ddr else "MemorySpec.default"
    body = "\n".join(state.lines)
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
  override val engineConfig: EngineConfig = {_engine_ctor(engine)},
  override val memory: MemorySpec = {mem_ctor}
) extends Accelerator(
  dataType = {_dtype_ctor(dtype)},
  inputShape = {class_name}.inputShape,
  modelGraph = Some({class_name}.graph),
  axiConfig = axiConfig,
  memory = memory,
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
        layer_count=state.layer_idx,
        layer_weights=state.layer_weights,
        layer_output_tensors=state.layer_output_tensors,
        layer_parents=state.layer_parents,
        layer_qparams=state.layer_qparams,
        warnings=state.warnings,
    )
