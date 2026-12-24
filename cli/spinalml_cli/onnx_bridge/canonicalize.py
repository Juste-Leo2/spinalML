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

        arr = weights[x_name].astype(np.float32)
        scale = weights[scale_name].astype(np.float32)
        zp = weights[zp_name].astype(np.float32) if zp_name is not None else np.zeros((), dtype=np.float32)
        if scale.size == 1:
            scale = scale.reshape(())
        elif scale.ndim == 1 and arr.ndim > 1:
            axis = int(node.attrs.get("axis", 1))
            if axis < 0:
                axis += arr.ndim
            bshape = [1] * arr.ndim
            bshape[axis] = int(scale.shape[0])
            scale = scale.reshape(bshape)
        if zp.size == 1:
            zp = zp.reshape(())
        elif zp.ndim == 1 and arr.ndim > 1:
            axis = int(node.attrs.get("axis", 1))
            if axis < 0:
                axis += arr.ndim
            bshape = [1] * arr.ndim
            bshape[axis] = int(zp.shape[0])
            zp = zp.reshape(bshape)

        folded = ((arr - zp) * scale).astype(np.float32)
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
        mm_node.op = "Gemm"
        mm_node.inputs = [mm_node.inputs[0], mm_node.inputs[1], flat_bias_name]
        mm_node.attrs = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}
        mm_node.outputs = [new_out]
        mm_node.out_shapes = dict(node.out_shapes) or mm_node.out_shapes
        mm_node.out_dtypes = dict(node.out_dtypes) or mm_node.out_dtypes
        graph.nodes.pop(i)
        _renumber_nodes(graph)
        return True, [f"fuse_matmul_bias_add: {mm_node.name or mm_idx} + {node.name or new_out} -> Gemm(bias=[{out_n}])"]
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
        name="normalize_conv_auto_pad",
        family="attribute_normalization",
        source_ops=("Conv",),
        target="Conv(explicit pads)",
        preconditions="auto_pad in (VALID, SAME_UPPER, SAME_LOWER) with known input and weight shapes",
        apply=_rule_normalize_conv_auto_pad,
    ),
]


def canonicalize_graph(
    graph: SpinalIrGraph,
    weights: Optional[Dict[str, np.ndarray]] = None,
    rules: Optional[List[CanonicalizeRule]] = None,
    max_iterations: int = 64,
) -> CanonicalizeResult:
    """Apply canonicalization rules until fixed point (in-place on `graph` and `weights`)."""
    active_rules = rules if rules is not None else CANONICALIZE_RULES
    w_dict = weights if weights is not None else {}
    res = CanonicalizeResult()

    for it in range(1, max_iterations + 1):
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
        res.warnings.append(f"canonicalize_graph hit max_iterations={max_iterations}")

    return res
