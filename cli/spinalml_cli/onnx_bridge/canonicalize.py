# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Extensible declarative canonicalization pass for SpinalIrGraph.

Applies generic rewrite rules in a fixed-point loop so `checker.py` and
`codegen.py` only ever see canonical SpinalML operators.

See `docs/onnx_canonicalization_contract_2026-12-19.md`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .ir import SpinalIrGraph, SpinalIrNode, SpinalIrTensor


RuleFn = Callable[
    [SpinalIrGraph, Dict[str, np.ndarray]],
    Tuple[bool, List[str]],
]


@dataclass(frozen=True)
class CanonicalizeRule:
    name: str
    family: str
    source_ops: Tuple[str, ...]
    target: str
    preconditions: str
    apply: RuleFn


@dataclass
class CanonicalizeResult:
    applied: List[str] = field(default_factory=list)
    iterations: int = 0
    warnings: List[str] = field(default_factory=list)


def _consumer_counts(graph: SpinalIrGraph) -> Counter:
    counts: Counter = Counter()
    for n in graph.nodes:
        for inp in n.inputs:
            if inp:
                counts[inp] += 1
    for out in graph.outputs:
        counts[out.name] += 1
    return counts


def _init_names(graph: SpinalIrGraph) -> set:
    return {t.name for t in graph.initializers}


def _replace_tensor_uses(graph: SpinalIrGraph, old_name: str, new_name: str) -> None:
    for n in graph.nodes:
        n.inputs = [new_name if inp == old_name else inp for inp in n.inputs]


def _set_initializer(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
    name: str,
    arr: np.ndarray,
    dtype_str: str,
) -> None:
    weights[name] = arr
    graph.value_shapes[name] = [int(d) for d in arr.shape]
    graph.value_dtypes[name] = dtype_str
    tensor_info = SpinalIrTensor(
        name=name,
        shape=[int(d) for d in arr.shape],
        dtype=dtype_str,
        byte_size=int(arr.nbytes),
        is_initializer=True,
    )
    for idx, t in enumerate(graph.initializers):
        if t.name == name:
            graph.initializers[idx] = tensor_info
            return
    graph.initializers.append(tensor_info)


def _renumber_nodes(graph: SpinalIrGraph) -> None:
    for idx, n in enumerate(graph.nodes):
        n.id = idx


# ---------------------------------------------------------------------------
# Family 1: Constant folding
# ---------------------------------------------------------------------------

def _rule_constant_to_initializer(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    for i, node in enumerate(graph.nodes):
        if node.op != "Constant" or not node.outputs:
            continue
        out_name = node.outputs[0]
        if out_name not in weights:
            continue
        arr = np.asarray(weights[out_name])
        val_attr = node.attrs.get("value")
        dtype_str = (
            val_attr.get("tensor_dtype")
            if isinstance(val_attr, dict) and val_attr.get("tensor_dtype")
            else graph.value_dtypes.get(out_name, "FLOAT")
        )
        _set_initializer(graph, weights, out_name, arr, dtype_str)
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"constant_to_initializer: {node.name or out_name} -> initializer {list(arr.shape)}"]
    return False, []


def _rule_const_fold_reshape(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for i, node in enumerate(graph.nodes):
        if node.op != "Reshape" or len(node.inputs) != 2:
            continue
        data_name, shape_name = node.inputs
        if data_name not in inits or shape_name not in inits:
            continue
        if data_name not in weights or shape_name not in weights:
            continue

        arr = weights[data_name]
        new_shape = tuple(int(v) for v in weights[shape_name].reshape(-1))
        allow_zero = int(node.attrs.get("allowzero", 0))
        if allow_zero == 0:
            resolved = []
            for d_idx, d in enumerate(new_shape):
                if d == 0:
                    resolved.append(int(arr.shape[d_idx]))
                else:
                    resolved.append(d)
            new_shape = tuple(resolved)

        folded = np.reshape(arr, new_shape).copy()
        out_name = node.outputs[0]
        dtype_str = graph.value_dtypes.get(data_name, "FLOAT")
        _set_initializer(graph, weights, out_name, folded, dtype_str)
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"const_fold_reshape: {node.name or out_name} -> initializer {list(folded.shape)}"]
    return False, []


def _dequantize_array(
    arr: np.ndarray,
    scale: np.ndarray,
    zp: Optional[np.ndarray] = None,
    axis: int = 1,
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    s = np.asarray(scale, dtype=np.float32)
    z = np.asarray(zp, dtype=np.float32) if zp is not None else np.zeros((), dtype=np.float32)
    if s.size == 1:
        s = s.reshape(())
    elif s.ndim == 1 and a.ndim > 1:
        ax = axis + a.ndim if axis < 0 else axis
        bshape = [1] * a.ndim
        bshape[ax] = int(s.shape[0])
        s = s.reshape(bshape)
    if z.size == 1:
        z = z.reshape(())
    elif z.ndim == 1 and a.ndim > 1:
        ax = axis + a.ndim if axis < 0 else axis
        bshape = [1] * a.ndim
        bshape[ax] = int(z.shape[0])
        z = z.reshape(bshape)
    return ((a - z) * s).astype(np.float32)


def _scalar_float(arr: np.ndarray) -> Optional[float]:
    a = np.asarray(arr, dtype=np.float64)
    return float(a.reshape(())) if a.size == 1 else None


def _scalar_int(arr: np.ndarray) -> Optional[int]:
    a = np.asarray(arr)
    return int(a.reshape(())) if a.size == 1 else None


def _rule_const_fold_dequantize(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for i, node in enumerate(graph.nodes):
        if node.op != "DequantizeLinear" or len(node.inputs) < 2:
            continue
        x_name, scale_name = node.inputs[0], node.inputs[1]
        zp_name = node.inputs[2] if len(node.inputs) >= 3 and node.inputs[2] else None
        if x_name not in inits or scale_name not in inits:
            continue
        if x_name not in weights or scale_name not in weights:
            continue
        if zp_name is not None and (zp_name not in inits or zp_name not in weights):
            continue

        folded = _dequantize_array(
            weights[x_name],
            weights[scale_name],
            weights[zp_name] if zp_name is not None else None,
            axis=int(node.attrs.get("axis", 1)),
        )
        out_name = node.outputs[0]
        _set_initializer(graph, weights, out_name, folded, "FLOAT")
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"const_fold_dequantize: {node.name or out_name} -> initializer {list(folded.shape)}"]
    return False, []


# ---------------------------------------------------------------------------
# Family 2: Static no-ops / shape normalization
# ---------------------------------------------------------------------------

def _rule_reshape_to_flatten(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for node in graph.nodes:
        if node.op != "Reshape" or len(node.inputs) != 2:
            continue
        data_name, shape_name = node.inputs
        if data_name in inits:
            continue
        in_sh = graph.value_shapes.get(data_name, [])
        out_name = node.outputs[0]
        out_sh = graph.value_shapes.get(out_name, [])
        if not out_sh and shape_name in weights:
            out_sh = [int(v) for v in weights[shape_name].reshape(-1)]
        if len(in_sh) < 3 or len(out_sh) != 2:
            continue
        batch = in_sh[0]
        if batch <= 0 or out_sh[0] != batch:
            continue
        tail_prod = 1
        for d in in_sh[1:]:
            if d <= 0:
                tail_prod = -1
                break
            tail_prod *= d
        if tail_prod <= 0 or out_sh[1] != tail_prod:
            continue

        node.op = "Flatten"
        node.inputs = [data_name]
        node.attrs = {"axis": 1}
        graph.value_shapes[out_name] = list(out_sh)
        node.out_shapes[out_name] = list(out_sh)
        return True, [f"reshape_to_flatten: {node.name or out_name} {in_sh} -> {out_sh}"]
    return False, []


# ---------------------------------------------------------------------------
# Family 3: Algebraic fusions
# ---------------------------------------------------------------------------

def _is_conv_bias_compatible(bias_arr: np.ndarray, out_c: int, rank: int) -> bool:
    """True if `bias_arr` broadcasts purely over the channel dimension `out_c`."""
    sh = list(bias_arr.shape)
    if sh == [out_c]:
        return True
    if rank == 4 and sh in ([out_c, 1, 1], [1, out_c, 1, 1]):
        return True
    if rank == 3 and sh in ([out_c, 1], [1, out_c, 1]):
        return True
    return False


def _rule_fuse_conv_bias_add(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    consumers = _consumer_counts(graph)
    prod_map: Dict[str, int] = {}
    for idx, n in enumerate(graph.nodes):
        if n.outputs:
            prod_map[n.outputs[0]] = idx

    for i, node in enumerate(graph.nodes):
        if node.op != "Add" or len(node.inputs) != 2:
            continue
        a, b = node.inputs
        if a in inits and b not in inits:
            act_name, bias_name = b, a
        elif b in inits and a not in inits:
            act_name, bias_name = a, b
        else:
            continue

        conv_idx = prod_map.get(act_name)
        if conv_idx is None:
            continue
        conv_node = graph.nodes[conv_idx]
        if conv_node.op != "Conv" or len(conv_node.inputs) >= 3:
            continue
        if consumers[act_name] != 1:
            continue
        if bias_name not in weights:
            continue

        w_shape = graph.value_shapes.get(conv_node.inputs[1], [])
        if len(w_shape) not in (3, 4):
            continue
        out_c = int(w_shape[0])
        bias_arr = weights[bias_name]
        if not _is_conv_bias_compatible(bias_arr, out_c, len(w_shape)):
            continue

        flat_bias_name = f"{bias_name}_fused_1d"
        flat_bias = bias_arr.reshape(out_c).copy()
        dtype_str = graph.value_dtypes.get(bias_name, "FLOAT")
        _set_initializer(graph, weights, flat_bias_name, flat_bias, dtype_str)

        old_conv_out = conv_node.outputs[0]
        new_out = node.outputs[0]
        conv_node.inputs = conv_node.inputs + [flat_bias_name]
        conv_node.outputs = [new_out]
        conv_node.out_shapes = dict(node.out_shapes) or {new_out: graph.value_shapes.get(old_conv_out, [])}
        conv_node.out_dtypes = dict(node.out_dtypes) or {new_out: graph.value_dtypes.get(old_conv_out, "FLOAT")}
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"fuse_conv_bias_add: {conv_node.name or conv_idx} + {node.name or new_out} -> Conv(bias=[{out_c}])"]
    return False, []


def _rule_fuse_matmul_bias_add(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    consumers = _consumer_counts(graph)
    prod_map: Dict[str, int] = {}
    for idx, n in enumerate(graph.nodes):
        if n.outputs:
            prod_map[n.outputs[0]] = idx

    for i, node in enumerate(graph.nodes):
        if node.op != "Add" or len(node.inputs) != 2:
            continue
        a, b = node.inputs
        if a in inits and b not in inits:
            act_name, bias_name = b, a
        elif b in inits and a not in inits:
            act_name, bias_name = a, b
        else:
            continue

        mm_idx = prod_map.get(act_name)
        if mm_idx is None:
            continue
        mm_node = graph.nodes[mm_idx]
        if mm_node.op != "MatMul" or len(mm_node.inputs) != 2:
            continue
        if mm_node.inputs[1] not in inits:
            continue
        if consumers[act_name] != 1:
            continue
        if bias_name not in weights:
            continue

        w_shape = graph.value_shapes.get(mm_node.inputs[1], [])
        if len(w_shape) != 2:
            continue
        out_n = int(w_shape[1])
        bias_arr = weights[bias_name]
        if list(bias_arr.shape) not in ([out_n], [1, out_n]):
            continue

        flat_bias_name = f"{bias_name}_fused_1d"
        flat_bias = bias_arr.reshape(out_n).copy()
        dtype_str = graph.value_dtypes.get(bias_name, "FLOAT")
        _set_initializer(graph, weights, flat_bias_name, flat_bias, dtype_str)

        new_out = node.outputs[0]
        merged_attrs = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}
        if "_qparams" in mm_node.attrs:
            qp = dict(mm_node.attrs["_qparams"])
            if "_qparams" in node.attrs:
                add_qp = node.attrs["_qparams"]
                if "out_scale" in add_qp:
                    qp["out_scale"] = add_qp["out_scale"]
                if "out_zp" in add_qp:
                    qp["out_zp"] = add_qp["out_zp"]
            merged_attrs["_qparams"] = qp
        mm_node.op = "Gemm"
        mm_node.inputs = [mm_node.inputs[0], mm_node.inputs[1], flat_bias_name]
        mm_node.attrs = merged_attrs
        mm_node.outputs = [new_out]
        mm_node.out_shapes = dict(node.out_shapes) or mm_node.out_shapes
        mm_node.out_dtypes = dict(node.out_dtypes) or mm_node.out_dtypes
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"fuse_matmul_bias_add: {mm_node.name or mm_idx} + {node.name or new_out} -> Gemm(bias=[{out_n}])"]
    return False, []


def _extract_spatial_pad(
    pad_node: SpinalIrNode,
    inits: set,
    weights: Dict[str, np.ndarray],
) -> Optional[List[int]]:
    if pad_node.op != "Pad" or not pad_node.inputs:
        return None
    if str(pad_node.attrs.get("mode", "constant")) != "constant":
        return None

    # Opset >= 11 stores pads/constant_value as inputs; opset <= 10 uses attrs.
    if len(pad_node.inputs) >= 2 and pad_node.inputs[1]:
        pads_in = pad_node.inputs[1]
        if pads_in not in inits or pads_in not in weights:
            return None
        raw_pads = [int(v) for v in np.asarray(weights[pads_in]).reshape(-1)]
    elif "pads" in pad_node.attrs:
        raw_pads = [int(v) for v in pad_node.attrs["pads"]]
    else:
        return None

    const_val = 0.0
    if len(pad_node.inputs) >= 3 and pad_node.inputs[2]:
        cv_in = pad_node.inputs[2]
        if cv_in not in inits or cv_in not in weights:
            return None
        const_arr = np.asarray(weights[cv_in], dtype=np.float64)
        if const_arr.size != 1:
            return None
        const_val = float(const_arr.reshape(()))
    elif "value" in pad_node.attrs:
        const_val = float(pad_node.attrs["value"])
    if const_val != 0.0 or len(raw_pads) % 2 != 0:
        return None

    rank = len(raw_pads) // 2
    if rank not in (3, 4):
        return None
    begins, ends = raw_pads[:rank], raw_pads[rank:]
    # Only spatial dimensions (after N, C) can fold into Conv pads.
    if any(p != 0 for p in begins[:2] + ends[:2]) or any(p < 0 for p in raw_pads):
        return None
    return begins[2:] + ends[2:]


def _rule_fold_pad_into_conv(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    consumers = _consumer_counts(graph)
    prod_map = {n.outputs[0]: idx for idx, n in enumerate(graph.nodes) if n.outputs}

    for conv_node in graph.nodes:
        if conv_node.op != "Conv" or not conv_node.inputs:
            continue
        if conv_node.attrs.get("auto_pad", "NOTSET") not in (None, "NOTSET"):
            continue
        pad_name = conv_node.inputs[0]
        pad_idx = prod_map.get(pad_name)
        if pad_idx is None or consumers[pad_name] != 1:
            continue
        pad_node = graph.nodes[pad_idx]
        sp_pads = _extract_spatial_pad(pad_node, inits, weights)
        if sp_pads is None:
            continue
        existing = list(conv_node.attrs.get("pads") or [0] * len(sp_pads))
        if len(existing) != len(sp_pads):
            continue
        merged = [existing[j] + sp_pads[j] for j in range(len(sp_pads))]

        conv_node.inputs = [pad_node.inputs[0]] + conv_node.inputs[1:]
        conv_node.attrs["pads"] = merged
        graph.nodes.pop(pad_idx)
        _renumber_nodes(graph)
        return True, [f"fold_pad_into_conv: {pad_node.name or pad_name} + {conv_node.name or conv_node.id} -> pads={merged}"]
    return False, []


def _compute_bn_fused_tensors(
    prev: SpinalIrNode,
    bn_node: SpinalIrNode,
    weights: Dict[str, np.ndarray],
    inits: set,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, bool]]:
    if prev.op not in ("Conv", "Gemm"):
        return None
    if prev.op == "Gemm":
        if float(prev.attrs.get("alpha", 1.0)) != 1.0 or float(prev.attrs.get("beta", 1.0)) != 1.0:
            return None
    if len(prev.inputs) < 2 or prev.inputs[1] not in inits or prev.inputs[1] not in weights:
        return None
    has_bias = len(prev.inputs) >= 3 and bool(prev.inputs[2])
    if has_bias and (prev.inputs[2] not in inits or prev.inputs[2] not in weights):
        return None

    _, scale_name, b_bn_name, mean_name, var_name = bn_node.inputs[:5]
    w = np.asarray(weights[prev.inputs[1]], dtype=np.float64)
    scale = np.asarray(weights[scale_name], dtype=np.float64).reshape(-1)
    b_bn = np.asarray(weights[b_bn_name], dtype=np.float64).reshape(-1)
    mean = np.asarray(weights[mean_name], dtype=np.float64).reshape(-1)
    var = np.asarray(weights[var_name], dtype=np.float64).reshape(-1)
    eps = float(bn_node.attrs.get("epsilon", 1e-5))
    factor = scale / np.sqrt(var + eps)
    out_c = int(factor.shape[0])

    if prev.op == "Conv":
        if w.ndim not in (3, 4) or w.shape[0] != out_c:
            return None
        bshape = (out_c,) + (1,) * (w.ndim - 1)
        w_new = (w * factor.reshape(bshape)).astype(np.float32)
    else:
        if w.ndim != 2:
            return None
        trans_b = int(prev.attrs.get("transB", 0))
        axis_len = w.shape[0] if trans_b else w.shape[1]
        if axis_len != out_c:
            return None
        fshape = (out_c, 1) if trans_b else (1, out_c)
        w_new = (w * factor.reshape(fshape)).astype(np.float32)

    b_orig = (
        np.asarray(weights[prev.inputs[2]], dtype=np.float64).reshape(out_c)
        if has_bias
        else np.zeros(out_c, dtype=np.float64)
    )
    b_new = ((b_orig - mean) * factor + b_bn).astype(np.float32)
    return w_new, b_new, out_c, has_bias


def _rule_fold_batchnorm(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    consumers = _consumer_counts(graph)
    prod_map = {n.outputs[0]: idx for idx, n in enumerate(graph.nodes) if n.outputs}

    for i, bn_node in enumerate(graph.nodes):
        if bn_node.op != "BatchNormalization" or len(bn_node.inputs) < 5 or len(bn_node.outputs) != 1:
            continue
        if int(bn_node.attrs.get("training_mode", 0)) != 0:
            continue
        x_name, scale_name, b_bn_name, mean_name, var_name = bn_node.inputs[:5]
        if any(n not in inits or n not in weights for n in (scale_name, b_bn_name, mean_name, var_name)):
            continue
        if consumers[x_name] != 1:
            continue
        prev_idx = prod_map.get(x_name)
        if prev_idx is None:
            continue
        prev = graph.nodes[prev_idx]
        fused = _compute_bn_fused_tensors(prev, bn_node, weights, inits)
        if fused is None:
            continue
        w_new, b_new, out_c, has_bias = fused

        w_out_name = f"{prev.inputs[1]}_bn_fused"
        b_out_name = f"{prev.inputs[2] if has_bias else (prev.name or prev.id)}_bn_bias_fused"
        _set_initializer(graph, weights, w_out_name, w_new, "FLOAT")
        _set_initializer(graph, weights, b_out_name, b_new, "FLOAT")

        new_out = bn_node.outputs[0]
        prev.inputs = [prev.inputs[0], w_out_name, b_out_name]
        prev.outputs = [new_out]
        prev.out_shapes = dict(bn_node.out_shapes) or prev.out_shapes
        prev.out_dtypes = dict(bn_node.out_dtypes) or prev.out_dtypes
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"fold_batchnorm: {prev.name or prev_idx} + {bn_node.name or new_out} -> {prev.op}(bias=[{out_c}])"]
    return False, []


def _rule_clip_to_relu(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for node in graph.nodes:
        if node.op != "Clip" or not node.inputs:
            continue

        min_val: Optional[float] = None
        max_val: Optional[float] = None
        if len(node.inputs) >= 2 and node.inputs[1]:
            if node.inputs[1] not in inits or node.inputs[1] not in weights:
                continue
            arr = np.asarray(weights[node.inputs[1]], dtype=np.float64)
            if arr.size != 1:
                continue
            min_val = float(arr.reshape(()))
        elif "min" in node.attrs:
            min_val = float(node.attrs["min"])

        if len(node.inputs) >= 3 and node.inputs[2]:
            if node.inputs[2] not in inits or node.inputs[2] not in weights:
                continue
            arr = np.asarray(weights[node.inputs[2]], dtype=np.float64)
            if arr.size != 1:
                continue
            max_val = float(arr.reshape(()))
        elif "max" in node.attrs:
            max_val = float(node.attrs["max"])

        is_zero_min = min_val is not None and min_val == 0.0
        is_unbounded_max = max_val is None or bool(np.isposinf(max_val))
        if not (is_zero_min and is_unbounded_max):
            continue

        node.op = "Relu"
        node.inputs = [node.inputs[0]]
        node.attrs = {}
        return True, [f"clip_to_relu: {node.name or node.outputs[0]} Clip(0, +inf) -> Relu"]
    return False, []


def _maybe_insert_implicit_relu(
    graph: SpinalIrGraph,
    node_idx: int,
    node: SpinalIrNode,
    y_zp_dtype: str,
    y_zp: Optional[int],
) -> bool:
    """UINT8 output with zero_point=0 guarantees y >= 0, i.e. a fused ReLU."""
    if y_zp_dtype != "UINT8" or y_zp != 0 or not node.outputs:
        return False
    orig_out = node.outputs[0]
    pre_relu = f"{orig_out}_pre_relu"
    node.outputs = [pre_relu]
    out_sh = dict(node.out_shapes)
    out_dt = dict(node.out_dtypes)
    if orig_out in graph.value_shapes:
        graph.value_shapes[pre_relu] = list(graph.value_shapes[orig_out])
    if orig_out in graph.value_dtypes:
        graph.value_dtypes[pre_relu] = graph.value_dtypes[orig_out]
    node.out_shapes = {pre_relu: graph.value_shapes[pre_relu]} if pre_relu in graph.value_shapes else {}
    node.out_dtypes = {pre_relu: graph.value_dtypes[pre_relu]} if pre_relu in graph.value_dtypes else {}
    relu_node = SpinalIrNode(
        id=node_idx + 1,
        name=f"{node.name or orig_out}_implicit_relu",
        op="Relu",
        domain="ai.onnx",
        inputs=[pre_relu],
        outputs=[orig_out],
        attrs={},
        out_shapes=out_sh,
        out_dtypes=out_dt,
        subgraphs=[],
    )
    graph.nodes.insert(node_idx + 1, relu_node)
    _renumber_nodes(graph)
    return True


def _rule_lower_qlinear_conv(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for i, node in enumerate(graph.nodes):
        if node.op != "QLinearConv" or len(node.inputs) < 8:
            continue
        x_name, xs_name, xzp_name, w_name, ws_name, wzp_name, ys_name, yzp_name = node.inputs[:8]
        b_name = node.inputs[8] if len(node.inputs) >= 9 and node.inputs[8] else None
        req = [xs_name, xzp_name, w_name, ws_name, wzp_name, ys_name, yzp_name]
        if b_name is not None:
            req.append(b_name)
        if any(n not in inits or n not in weights for n in req):
            continue

        x_scale = _scalar_float(weights[xs_name])
        y_scale = _scalar_float(weights[ys_name])
        x_zp = _scalar_int(weights[xzp_name])
        y_zp = _scalar_int(weights[yzp_name])
        if x_scale is None or y_scale is None:
            continue

        w_f = _dequantize_array(weights[w_name], weights[ws_name], weights[wzp_name], axis=0)
        w_out = f"{w_name}_deq"
        _set_initializer(graph, weights, w_out, w_f, "FLOAT")

        new_inputs = [x_name, w_out]
        if b_name is not None:
            b_arr = np.asarray(weights[b_name], dtype=np.float32).reshape(-1)
            ws_arr = np.asarray(weights[ws_name], dtype=np.float32).reshape(-1)
            b_scale = x_scale * (ws_arr if ws_arr.size == b_arr.size else float(ws_arr.reshape(())))
            b_f = (b_arr * b_scale).astype(np.float32)
            b_out = f"{b_name}_deq"
            _set_initializer(graph, weights, b_out, b_f, "FLOAT")
            new_inputs.append(b_out)

        qparams = {"in_scale": x_scale, "out_scale": y_scale}
        if x_zp is not None:
            qparams["in_zp"] = x_zp
        if y_zp is not None:
            qparams["out_zp"] = y_zp

        y_zp_dtype = graph.value_dtypes.get(yzp_name, "")
        node.op = "Conv"
        node.domain = "ai.onnx"
        node.inputs = new_inputs
        node.attrs["_qparams"] = qparams
        added_relu = _maybe_insert_implicit_relu(graph, i, node, y_zp_dtype, y_zp)
        tag = "Conv + Relu" if added_relu else "Conv"
        return True, [f"lower_qlinear_conv: {node.name or node.outputs[0]} -> {tag}"]
    return False, []


def _rule_lower_qlinear_matmul(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for i, node in enumerate(graph.nodes):
        if node.op != "QLinearMatMul" or len(node.inputs) < 8:
            continue
        a_name, as_name, azp_name, b_name, bs_name, bzp_name, ys_name, yzp_name = node.inputs[:8]
        req = [as_name, azp_name, b_name, bs_name, bzp_name, ys_name, yzp_name]
        if any(n not in inits or n not in weights for n in req):
            continue

        a_scale = _scalar_float(weights[as_name])
        y_scale = _scalar_float(weights[ys_name])
        a_zp = _scalar_int(weights[azp_name])
        y_zp = _scalar_int(weights[yzp_name])
        if a_scale is None or y_scale is None:
            continue

        b_arr = np.asarray(weights[b_name])
        if b_arr.ndim != 2:
            continue
        # Per-channel MatMul RHS scale matches output dimension (axis=1).
        b_f = _dequantize_array(b_arr, weights[bs_name], weights[bzp_name], axis=1)
        b_out = f"{b_name}_deq"
        _set_initializer(graph, weights, b_out, b_f, "FLOAT")

        qparams = {"in_scale": a_scale, "out_scale": y_scale}
        if a_zp is not None:
            qparams["in_zp"] = a_zp
        if y_zp is not None:
            qparams["out_zp"] = y_zp

        y_zp_dtype = graph.value_dtypes.get(yzp_name, "")
        node.op = "MatMul"
        node.domain = "ai.onnx"
        node.inputs = [a_name, b_out]
        node.attrs["_qparams"] = qparams
        added_relu = _maybe_insert_implicit_relu(graph, i, node, y_zp_dtype, y_zp)
        tag = "MatMul + Relu" if added_relu else "MatMul"
        return True, [f"lower_qlinear_matmul: {node.name or node.outputs[0]} -> {tag}"]
    return False, []


def _rule_lower_qlinear_add(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    inits = _init_names(graph)
    for node in graph.nodes:
        if node.op != "QLinearAdd" or len(node.inputs) < 8:
            continue
        a_name, as_name, azp_name, b_name, bs_name, bzp_name, cs_name, czp_name = node.inputs[:8]
        if cs_name not in inits or cs_name not in weights or czp_name not in inits or czp_name not in weights:
            continue

        if a_name in inits and b_name not in inits:
            act_name, init_name, init_s, init_zp = b_name, a_name, as_name, azp_name
        elif b_name in inits and a_name not in inits:
            act_name, init_name, init_s, init_zp = a_name, b_name, bs_name, bzp_name
        else:
            continue

        if any(n not in inits or n not in weights for n in (init_name, init_s, init_zp)):
            continue

        c_scale = _scalar_float(weights[cs_name])
        c_zp = _scalar_int(weights[czp_name])
        if c_scale is None:
            continue

        init_f = _dequantize_array(weights[init_name], weights[init_s], weights[init_zp], axis=0)
        init_out = f"{init_name}_deq"
        _set_initializer(graph, weights, init_out, init_f, "FLOAT")

        qparams = {"out_scale": c_scale}
        if c_zp is not None:
            qparams["out_zp"] = c_zp

        node.op = "Add"
        node.domain = "ai.onnx"
        node.inputs = [act_name, init_out]
        node.attrs["_qparams"] = qparams
        return True, [f"lower_qlinear_add: {node.name or node.outputs[0]} -> Add"]
    return False, []


def _rule_lower_qlinear_global_avg_pool(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    for node in graph.nodes:
        if node.op != "QLinearGlobalAveragePool" or not node.inputs:
            continue
        node.op = "GlobalAveragePool"
        node.domain = "ai.onnx"
        node.inputs = [node.inputs[0]]
        return True, [f"lower_qlinear_global_avg_pool: {node.name or node.outputs[0]} -> GlobalAveragePool"]
    return False, []


# ---------------------------------------------------------------------------
# Family 5: Attribute normalization
# ---------------------------------------------------------------------------

def _rule_normalize_conv_auto_pad(
    graph: SpinalIrGraph,
    weights: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    """Convert ONNX `auto_pad` (VALID / SAME_UPPER / SAME_LOWER) into explicit `pads`."""
    for node in graph.nodes:
        if node.op != "Conv":
            continue
        auto_pad = node.attrs.get("auto_pad", "NOTSET")
        if auto_pad in (None, "NOTSET"):
            continue
        if auto_pad == "VALID":
            w_sh = graph.value_shapes.get(node.inputs[1], []) if len(node.inputs) >= 2 else []
            spatial_rank = max(len(w_sh) - 2, 1)
            node.attrs["pads"] = [0] * (2 * spatial_rank)
            node.attrs["auto_pad"] = "NOTSET"
            return True, [f"normalize_conv_auto_pad: {node.name or node.id} VALID -> pads={node.attrs['pads']}"]
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            if len(node.inputs) < 2:
                continue
            in_sh = graph.value_shapes.get(node.inputs[0], [])
            w_sh = graph.value_shapes.get(node.inputs[1], [])
            if len(in_sh) < 3 or len(w_sh) != len(in_sh):
                continue
            spatial_rank = len(in_sh) - 2
            ks = node.attrs.get("kernel_shape") or w_sh[2:]
            strides = node.attrs.get("strides") or [1] * spatial_rank
            dilations = node.attrs.get("dilations") or [1] * spatial_rank
            starts: List[int] = []
            ends: List[int] = []
            for d in range(spatial_rank):
                in_d = int(in_sh[2 + d])
                eff_k = (int(ks[d]) - 1) * int(dilations[d]) + 1
                st_d = int(strides[d])
                out_d = (in_d + st_d - 1) // st_d
                pad_total = max((out_d - 1) * st_d + eff_k - in_d, 0)
                if auto_pad == "SAME_UPPER":
                    p0 = pad_total // 2
                    p1 = pad_total - p0
                else:
                    p1 = pad_total // 2
                    p0 = pad_total - p1
                starts.append(p0)
                ends.append(p1)
            node.attrs["pads"] = starts + ends
            node.attrs["auto_pad"] = "NOTSET"
            return True, [f"normalize_conv_auto_pad: {node.name or node.id} {auto_pad} -> pads={node.attrs['pads']}"]
    return False, []


# ---------------------------------------------------------------------------
# Extensible registry (add new generic rules here as new model families arrive)
# ---------------------------------------------------------------------------

CANONICALIZE_RULES: List[CanonicalizeRule] = [
    CanonicalizeRule(
        name="constant_to_initializer",
        family="constant_folding",
        source_ops=("Constant",),
        target="initializer",
        preconditions="Constant node payload already extracted into weights",
        apply=_rule_constant_to_initializer,
    ),
    CanonicalizeRule(
        name="const_fold_dequantize",
        family="constant_folding",
        source_ops=("DequantizeLinear",),
        target="initializer",
        preconditions="Quantized tensor, scale, and optional zero_point are static initializers",
        apply=_rule_const_fold_dequantize,
    ),
    CanonicalizeRule(
        name="const_fold_reshape",
        family="constant_folding",
        source_ops=("Reshape",),
        target="initializer",
        preconditions="Both data and target shape inputs are static initializers",
        apply=_rule_const_fold_reshape,
    ),
    CanonicalizeRule(
        name="lower_qlinear_conv",
        family="quantization_lowering",
        source_ops=("QLinearConv",),
        target="Conv",
        preconditions="Static quantized weights, scales, zero-points, and optional int32 bias",
        apply=_rule_lower_qlinear_conv,
    ),
    CanonicalizeRule(
        name="lower_qlinear_matmul",
        family="quantization_lowering",
        source_ops=("QLinearMatMul",),
        target="MatMul",
        preconditions="Static quantized 2D RHS, scales, and zero-points",
        apply=_rule_lower_qlinear_matmul,
    ),
    CanonicalizeRule(
        name="lower_qlinear_add",
        family="quantization_lowering",
        source_ops=("QLinearAdd",),
        target="Add",
        preconditions="One operand is a static quantized initializer (cascades into bias fusion)",
        apply=_rule_lower_qlinear_add,
    ),
    CanonicalizeRule(
        name="lower_qlinear_global_avg_pool",
        family="quantization_lowering",
        source_ops=("QLinearGlobalAveragePool",),
        target="GlobalAveragePool",
        preconditions="Quantized global average pooling lowered to canonical GlobalAveragePool",
        apply=_rule_lower_qlinear_global_avg_pool,
    ),
    CanonicalizeRule(
        name="reshape_to_flatten",
        family="static_shape",
        source_ops=("Reshape",),
        target="Flatten(axis=1)",
        preconditions="Activation rank >= 3 reshaped to [batch, prod(rest)]",
        apply=_rule_reshape_to_flatten,
    ),
    CanonicalizeRule(
        name="fuse_conv_bias_add",
        family="algebraic_fusion",
        source_ops=("Conv", "Add"),
        target="Conv(bias)",
        preconditions="Conv without bias, single consumer, Add with channel-broadcastable initializer",
        apply=_rule_fuse_conv_bias_add,
    ),
    CanonicalizeRule(
        name="fuse_matmul_bias_add",
        family="algebraic_fusion",
        source_ops=("MatMul", "Add"),
        target="Gemm(bias)",
        preconditions="MatMul with static 2D RHS, single consumer, Add with [N] or [1, N] initializer",
        apply=_rule_fuse_matmul_bias_add,
    ),
    CanonicalizeRule(
        name="fold_batchnorm",
        family="algebraic_fusion",
        source_ops=("Conv", "Gemm", "BatchNormalization"),
        target="Conv/Gemm(folded BN)",
        preconditions="Inference BatchNormalization with static params after single-consumer Conv/Gemm",
        apply=_rule_fold_batchnorm,
    ),
    CanonicalizeRule(
        name="fold_pad_into_conv",
        family="attribute_normalization",
        source_ops=("Pad", "Conv"),
        target="Conv(explicit pads)",
        preconditions="Constant zero Pad on spatial axes only, single consumer Conv with auto_pad=NOTSET",
        apply=_rule_fold_pad_into_conv,
    ),
    CanonicalizeRule(
        name="clip_to_relu",
        family="attribute_normalization",
        source_ops=("Clip",),
        target="Relu",
        preconditions="Static min=0 and max omitted or +inf",
        apply=_rule_clip_to_relu,
    ),
    CanonicalizeRule(
        name="normalize_conv_auto_pad",
        family="attribute_normalization",
        source_ops=("Conv",),
        target="Conv(explicit pads)",
        preconditions="auto_pad in (VALID, SAME_UPPER, SAME_LOWER) with known input and weight shapes",
        apply=_rule_normalize_conv_auto_pad,
    ),
]


_UPSTREAM_QDQ_PASSTHROUGH = {"DequantizeLinear", "QuantizeLinear", "Identity", "Dropout", "Flatten"}
_DOWNSTREAM_QDQ_PASSTHROUGH = {"QuantizeLinear", "DequantizeLinear", "Relu", "Identity", "Dropout"}
_UPSTREAM_CONCAT_PASSTHROUGH = {
    "DequantizeLinear", "QuantizeLinear", "Relu", "Identity", "Dropout",
    "MaxPool", "AveragePool", "GlobalAveragePool",
}


def _is_zero_zp(zp: Optional[int]) -> bool:
    return zp is None or zp == 0


def _scales_close(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(1e-9, 1e-6 * max(abs(a), abs(b)))


def _read_qdq_params(
    qnode: SpinalIrNode,
    inits: set,
    weights: Dict[str, np.ndarray],
) -> Tuple[Optional[float], Optional[int]]:
    if len(qnode.inputs) < 2:
        return None, None
    s_name = qnode.inputs[1]
    if s_name not in inits or s_name not in weights:
        return None, None
    sc = _scalar_float(weights[s_name])
    zp: Optional[int] = None
    if len(qnode.inputs) >= 3 and qnode.inputs[2] and qnode.inputs[2] in inits and qnode.inputs[2] in weights:
        zp = _scalar_int(weights[qnode.inputs[2]])
    return sc, zp


def _find_upstream_qparams(
    start: str,
    prod_map: Dict[str, SpinalIrNode],
    inits: set,
    weights: Dict[str, np.ndarray],
) -> Tuple[Optional[float], Optional[int]]:
    cur = start
    seen = set()
    while cur in prod_map and cur not in seen:
        seen.add(cur)
        pn = prod_map[cur]
        if pn.op in ("DequantizeLinear", "QuantizeLinear"):
            sc, zp = _read_qdq_params(pn, inits, weights)
            if sc is not None:
                return sc, zp
        if pn.op in _UPSTREAM_QDQ_PASSTHROUGH and pn.inputs:
            cur = pn.inputs[0]
        else:
            break
    return None, None


def _find_downstream_qparams(
    start: str,
    consumers_map: Dict[str, List[SpinalIrNode]],
    inits: set,
    weights: Dict[str, np.ndarray],
) -> Tuple[Optional[float], Optional[int]]:
    cur = start
    seen = set()
    while cur not in seen:
        seen.add(cur)
        c_list = consumers_map.get(cur, [])
        if len(c_list) != 1:
            break
        cn = c_list[0]
        if cn.op in ("QuantizeLinear", "DequantizeLinear"):
            sc, zp = _read_qdq_params(cn, inits, weights)
            if sc is not None:
                return sc, zp
        if cn.op in _DOWNSTREAM_QDQ_PASSTHROUGH and cn.outputs:
            cur = cn.outputs[0]
        else:
            break
    return None, None


def _extract_qdq_activation_qparams(graph: SpinalIrGraph, weights: Dict[str, np.ndarray]) -> None:
    """Propagate scale/zero_point from surrounding QDQ activation nodes into Conv/Gemm/MatMul."""
    inits = _init_names(graph)
    consumers_map: Dict[str, List[SpinalIrNode]] = {}
    prod_map: Dict[str, SpinalIrNode] = {}
    for n in graph.nodes:
        if n.outputs:
            prod_map[n.outputs[0]] = n
        for inp in n.inputs:
            if inp:
                consumers_map.setdefault(inp, []).append(n)

    for node in graph.nodes:
        if node.op not in ("Conv", "Gemm", "MatMul") or not node.inputs or not node.outputs:
            continue
        qp = dict(node.attrs.get("_qparams", {}))
        if "in_scale" not in qp:
            sc, zp = _find_upstream_qparams(node.inputs[0], prod_map, inits, weights)
            if sc is not None:
                qp["in_scale"] = sc
                if zp is not None:
                    qp["in_zp"] = zp
        if "out_scale" not in qp:
            sc, zp = _find_downstream_qparams(node.outputs[0], consumers_map, inits, weights)
            if sc is not None:
                qp["out_scale"] = sc
                if zp is not None:
                    qp["out_zp"] = zp
        if qp:
            node.attrs["_qparams"] = qp


def _tag_qdq_warning_reasons(graph: SpinalIrGraph, weights: Dict[str, np.ndarray]) -> None:
    """Attach explicit warning reason when a Q/DQ node has non-zero zero_point."""
    inits = _init_names(graph)
    for node in graph.nodes:
        if node.op not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        _, zp = _read_qdq_params(node, inits, weights)
        if not _is_zero_zp(zp):
            node.attrs["_qdq_warn_reason"] = (
                f"has non-zero zero_point={zp} (not supported by symmetric I8)"
            )


def _trace_concat_branch(
    start: str,
    prod_map: Dict[str, SpinalIrNode],
    consumers_map: Dict[str, List[SpinalIrNode]],
) -> Tuple[Optional[SpinalIrNode], List[SpinalIrNode]]:
    cur = start
    seen = set()
    qdq_nodes: List[SpinalIrNode] = []
    while cur in prod_map and cur not in seen:
        seen.add(cur)
        if len(consumers_map.get(cur, [])) != 1:
            return None, []
        pn = prod_map[cur]
        if pn.op in ("Conv", "Gemm", "MatMul"):
            return pn, qdq_nodes
        if pn.op in ("QuantizeLinear", "DequantizeLinear"):
            qdq_nodes.append(pn)
        if pn.op in _UPSTREAM_CONCAT_PASSTHROUGH and pn.inputs:
            cur = pn.inputs[0]
        else:
            return None, []
    return None, []


def _find_concat_downstream_q(
    concat_node: SpinalIrNode,
    consumers_map: Dict[str, List[SpinalIrNode]],
    inits: set,
    weights: Dict[str, np.ndarray],
) -> Tuple[Optional[float], Optional[int], Optional[SpinalIrNode]]:
    if not concat_node.outputs:
        return None, None, None
    c_list = consumers_map.get(concat_node.outputs[0], [])
    if len(c_list) == 1 and c_list[0].op == "QuantizeLinear":
        qn = c_list[0]
        sc, zp = _read_qdq_params(qn, inits, weights)
        if sc is not None:
            return sc, zp, qn
    return None, None, None


def _unify_concat_qparams(graph: SpinalIrGraph, weights: Dict[str, np.ndarray]) -> List[str]:
    """Rescale Concat branch producers to a single shared output scale when zero_point==0."""
    inits = _init_names(graph)
    consumers_map: Dict[str, List[SpinalIrNode]] = {}
    prod_map: Dict[str, SpinalIrNode] = {}
    for n in graph.nodes:
        if n.outputs:
            prod_map[n.outputs[0]] = n
        for inp in n.inputs:
            if inp:
                consumers_map.setdefault(inp, []).append(n)

    msgs: List[str] = []
    for node in graph.nodes:
        if node.op != "Concat" or len(node.inputs) < 2:
            continue
        branches = [_trace_concat_branch(inp, prod_map, consumers_map) for inp in node.inputs]
        producers = [b[0] for b in branches]
        if any(p is None or "_qparams" not in p.attrs for p in producers):
            continue
        if any(not _is_zero_zp(p.attrs["_qparams"].get("out_zp")) for p in producers if p is not None):
            continue
        branch_scales = [float(p.attrs["_qparams"]["out_scale"]) for p in producers if p is not None and "out_scale" in p.attrs["_qparams"]]
        if len(branch_scales) != len(producers):
            continue

        ds_scale, ds_zp, ds_qnode = _find_concat_downstream_q(node, consumers_map, inits, weights)
        if ds_scale is not None and not _is_zero_zp(ds_zp):
            continue
        target_scale = ds_scale if ds_scale is not None else max(branch_scales)

        updated = 0
        for prod, qdq_nodes in branches:
            assert prod is not None
            qp = dict(prod.attrs["_qparams"])
            old_sc = float(qp["out_scale"])
            if not _scales_close(old_sc, target_scale):
                qp["out_scale"] = target_scale
                prod.attrs["_qparams"] = qp
                updated += 1
            for qn in qdq_nodes:
                _, qzp = _read_qdq_params(qn, inits, weights)
                if _is_zero_zp(qzp):
                    qn.attrs["_qdq_absorbed"] = True

        ds_already_absorbed = bool(ds_qnode is not None and ds_qnode.attrs.get("_qdq_absorbed"))
        if ds_qnode is not None and _is_zero_zp(ds_zp):
            ds_qnode.attrs["_qdq_absorbed"] = True

        if updated or (ds_qnode is not None and not ds_already_absorbed):
            msgs.append(
                f"unify_concat_qparams: {node.name or node.id} -> scale={target_scale:.6g} "
                f"({updated}/{len(producers)} branches rescaled)"
            )
    return msgs


_ABSORB_UPSTREAM_OPS = _UPSTREAM_CONCAT_PASSTHROUGH | {"Flatten"}
_ABSORB_DOWNSTREAM_OPS = _DOWNSTREAM_QDQ_PASSTHROUGH | {"MaxPool", "AveragePool", "Flatten"}


def _matches_upstream_out_scale(
    start: str,
    target_scale: float,
    prod_map: Dict[str, SpinalIrNode],
) -> bool:
    cur = start
    seen = set()
    while cur in prod_map and cur not in seen:
        seen.add(cur)
        pn = prod_map[cur]
        if pn.op in ("Conv", "Gemm", "MatMul"):
            return _scales_close(target_scale, pn.attrs.get("_qparams", {}).get("out_scale"))
        if pn.op in _ABSORB_UPSTREAM_OPS and pn.inputs:
            cur = pn.inputs[0]
        else:
            return False
    return False


def _matches_downstream_in_scale(
    start: str,
    target_scale: float,
    consumers_map: Dict[str, List[SpinalIrNode]],
) -> bool:
    cur = start
    seen = set()
    while cur not in seen:
        seen.add(cur)
        c_list = consumers_map.get(cur, [])
        if not c_list:
            return False
        if any(c.op in ("Conv", "Gemm", "MatMul") for c in c_list):
            return all(
                c.op in ("Conv", "Gemm", "MatMul")
                and _scales_close(target_scale, c.attrs.get("_qparams", {}).get("in_scale"))
                for c in c_list
            )
        if len(c_list) == 1 and c_list[0].op in _ABSORB_DOWNSTREAM_OPS and c_list[0].outputs:
            cur = c_list[0].outputs[0]
        else:
            return False
    return False


def _mark_matched_qdq_absorbed(graph: SpinalIrGraph, weights: Dict[str, np.ndarray]) -> None:
    """Silence redundant warnings for symmetric Q/DQ nodes whose scale matches an adjacent op."""
    inits = _init_names(graph)
    consumers_map: Dict[str, List[SpinalIrNode]] = {}
    prod_map: Dict[str, SpinalIrNode] = {}
    for n in graph.nodes:
        if n.outputs:
            prod_map[n.outputs[0]] = n
        for inp in n.inputs:
            if inp:
                consumers_map.setdefault(inp, []).append(n)

    for node in graph.nodes:
        if node.op not in ("QuantizeLinear", "DequantizeLinear") or node.attrs.get("_qdq_absorbed"):
            continue
        sc, zp = _read_qdq_params(node, inits, weights)
        if sc is None or not _is_zero_zp(zp):
            continue
        if node.inputs and _matches_upstream_out_scale(node.inputs[0], sc, prod_map):
            node.attrs["_qdq_absorbed"] = True
        elif node.outputs and _matches_downstream_in_scale(node.outputs[0], sc, consumers_map):
            node.attrs["_qdq_absorbed"] = True


def _collect_referenced_names(graph: SpinalIrGraph) -> set:
    refs: set = {out.name for out in graph.outputs if out.name}
    for node in graph.nodes:
        for inp in node.inputs:
            if inp:
                refs.add(inp)
        for sg in node.subgraphs:
            refs.update(_collect_referenced_names(sg))
    return refs


def _prune_unused_initializers(graph: SpinalIrGraph, weights: Dict[str, np.ndarray]) -> int:
    refs = _collect_referenced_names(graph)
    io_names = {t.name for t in graph.inputs} | {t.name for t in graph.outputs}
    kept: List[SpinalIrTensor] = []
    removed = 0
    for init in graph.initializers:
        if init.name in refs:
            kept.append(init)
            continue
        removed += 1
        weights.pop(init.name, None)
        if init.name not in io_names:
            graph.value_shapes.pop(init.name, None)
            graph.value_dtypes.pop(init.name, None)
    if removed:
        graph.initializers = kept
    return removed


def canonicalize_graph(
    graph: SpinalIrGraph,
    weights: Optional[Dict[str, np.ndarray]] = None,
    rules: Optional[List[CanonicalizeRule]] = None,
    max_iterations: Optional[int] = None,
) -> CanonicalizeResult:
    """Apply canonicalization rules until fixed point (in-place on `graph` and `weights`)."""
    active_rules = rules if rules is not None else CANONICALIZE_RULES
    w_dict = weights if weights is not None else {}
    eff_max = max(256, 8 * len(graph.nodes)) if max_iterations is None else max_iterations
    res = CanonicalizeResult()

    for it in range(1, eff_max + 1):
        changed_any = False
        for rule in active_rules:
            changed, msgs = rule.apply(graph, w_dict)
            if changed:
                res.applied.extend(msgs)
                changed_any = True
                break  # restart from rule 0 so cascading fusions fire deterministically
        res.iterations = it
        if not changed_any:
            break
    else:
        res.warnings.append(f"canonicalize_graph hit max_iterations={eff_max}")

    _extract_qdq_activation_qparams(graph, w_dict)
    _tag_qdq_warning_reasons(graph, w_dict)
    res.applied.extend(_unify_concat_qparams(graph, w_dict))
    _mark_matched_qdq_absorbed(graph, w_dict)
    _prune_unused_initializers(graph, w_dict)
    return res
