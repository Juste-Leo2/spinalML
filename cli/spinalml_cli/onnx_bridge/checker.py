# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Validation and compatibility report generator for SpinalIrGraph."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ir import SpinalIrGraph, SpinalIrNode
from .ops import OpStatus, lookup_op


@dataclass
class OpUsageRow:
    domain: str
    op: str
    count: int
    status: OpStatus
    target: str
    engine_ok: bool
    note: str = ""


@dataclass
class CheckReport:
    model_name: str
    engine: str
    opset_imports: Dict[str, int]
    num_nodes: int
    num_initializers: int
    weight_bytes: int
    inputs: List[Tuple[str, List[int], str]]
    outputs: List[Tuple[str, List[int], str]]
    op_rows: List[OpUsageRow] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "engine": self.engine,
            "ok": self.ok,
            "opset_imports": self.opset_imports,
            "num_nodes": self.num_nodes,
            "num_initializers": self.num_initializers,
            "weight_bytes": self.weight_bytes,
            "inputs": [{"name": n, "shape": s, "dtype": d} for n, s, d in self.inputs],
            "outputs": [{"name": n, "shape": s, "dtype": d} for n, s, d in self.outputs],
            "ops": [
                {
                    "domain": r.domain,
                    "op": r.op,
                    "count": r.count,
                    "status": r.status.value,
                    "target": r.target,
                    "engine_ok": r.engine_ok,
                    "note": r.note,
                }
                for r in self.op_rows
            ],
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _iter_all_nodes(graph: SpinalIrGraph):
    for node in graph.nodes:
        yield node
        for sg in node.subgraphs:
            yield from _iter_all_nodes(sg)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _check_concat(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    ok = True
    if len(node.inputs) != 2:
        errors.append(f"[HW_CONSTRAINT] {label}: Concat currently supports exactly 2 inputs, got {len(node.inputs)}")
        ok = False
    axis = node.attrs.get("axis", 0)
    in_shape = graph.value_shapes.get(node.inputs[0], []) if node.inputs else []
    if not in_shape:
        if axis not in (0, 1, -1):
            warnings.append(f"{label}: shape unknown, cannot verify Concat axis={axis}")
        return ok
    rank = len(in_shape)
    eff_axis = rank + axis if axis < 0 else axis
    # ONNX NCHW (rank=4) / NCL (rank=3): axis=1 is channel (maps to SpinalML axis=-1).
    # ONNX rank <= 2: axis=0 or last axis (rank - 1).
    is_ch_axis = rank in (2, 3, 4) and eff_axis == 1
    if is_ch_axis and engine == "dataflow":
        errors.append(f"[ENGINE_LIMIT] {label}: Concat on channel/last axis ({axis}) requires engine 'folded' (not 'dataflow')")
        return False
    if not (is_ch_axis or eff_axis == 0):
        expected = "0 or channel (1)" if rank in (3, 4) else f"0 or -1/{rank - 1}"
        errors.append(f"[HW_CONSTRAINT] {label}: Concat axis={axis} unsupported for rank {rank} (expected {expected})")
        return False
    return ok


def _check_conv(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    ok = True
    group = node.attrs.get("group", 1)
    if group not in (1, None):
        errors.append(f"[HW_CONSTRAINT] {label}: grouped/depthwise Conv (group={group}) is not yet lowered")
        ok = False
    dilations = node.attrs.get("dilations", [])
    if any(d != 1 for d in dilations):
        errors.append(f"[HW_CONSTRAINT] {label}: dilated Conv (dilations={dilations}) is not yet lowered")
        ok = False
    ks = node.attrs.get("kernel_shape", [])
    if len(ks) not in (0, 1, 2):
        errors.append(f"[HW_CONSTRAINT] {label}: only 1D/2D Conv supported, got kernel_shape={ks}")
        ok = False
    elif len(ks) == 2 and ks[0] != ks[1]:
        errors.append(f"[HW_CONSTRAINT] {label}: Conv2D requires square kernel, got kernel_shape={ks}")
        ok = False
    elif len(node.inputs) >= 2:
        w_sh = graph.value_shapes.get(node.inputs[1], [])
        if len(w_sh) == 4 and w_sh[2] != w_sh[3]:
            errors.append(f"[HW_CONSTRAINT] {label}: Conv2D requires square kernel, got weight shape={w_sh}")
            ok = False
    auto_pad = node.attrs.get("auto_pad", "NOTSET")
    pads = node.attrs.get("pads", [])
    if engine == "dataflow":
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            errors.append(f"[ENGINE_LIMIT] {label}: auto_pad='{auto_pad}' requires Conv2D padding (supported on engine 'folded' only)")
            ok = False
        elif any(p != 0 for p in pads):
            errors.append(f"[ENGINE_LIMIT] {label}: explicit pads={pads} requires Conv2D padding (supported on engine 'folded' only)")
            ok = False
    strides = node.attrs.get("strides", [])
    if any(s != 1 for s in strides):
        errors.append(f"[HW_CONSTRAINT] {label}: Conv strides={strides} is not yet supported in LayerSpec.Conv2D/Conv1D")
        ok = False
    return ok


def _check_pool(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    ok = True
    ks = node.attrs.get("kernel_shape", [])
    st = node.attrs.get("strides", ks)
    if len(ks) not in (0, 1, 2):
        errors.append(f"[HW_CONSTRAINT] {label}: only 1D/2D pooling supported, got kernel_shape={ks}")
        ok = False
    elif len(ks) == 2 and ks[0] != ks[1]:
        errors.append(f"[HW_CONSTRAINT] {label}: {node.op} requires square kernel, got kernel_shape={ks}")
        ok = False
    if len(st) == 2 and st[0] != st[1]:
        errors.append(f"[HW_CONSTRAINT] {label}: {node.op} requires equal H/W strides, got strides={st}")
        ok = False
    auto_pad = node.attrs.get("auto_pad", "NOTSET")
    pads = node.attrs.get("pads", [])
    if auto_pad in ("SAME_UPPER", "SAME_LOWER") or any(p != 0 for p in pads):
        errors.append(f"[HW_CONSTRAINT] {label}: padded {node.op} (auto_pad={auto_pad}, pads={pads}) is not yet lowered")
        ok = False
    if node.op == "AveragePool" and len(ks) == 2 and ks[0] == ks[1] and not _is_pow2(ks[0] * ks[1]):
        errors.append(f"[HW_CONSTRAINT] {label}: AvgPool2D requires power-of-2 window area (got {ks[0]}x{ks[1]}={ks[0] * ks[1]})")
        ok = False
    return ok


def _check_global_pool(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    if not node.inputs:
        return True
    in_sh = graph.value_shapes.get(node.inputs[0], [])
    if len(in_sh) != 4 or in_sh[2] <= 0 or in_sh[3] <= 0:
        return True
    if in_sh[2] != in_sh[3]:
        errors.append(f"[HW_CONSTRAINT] {label}: {node.op} requires square spatial shape, got {in_sh}")
        return False
    if node.op == "GlobalAveragePool" and not _is_pow2(in_sh[2] * in_sh[3]):
        errors.append(f"[HW_CONSTRAINT] {label}: GlobalAveragePool lowers to AvgPool2D requiring power-of-2 area (got {in_sh[2]}x{in_sh[3]}={in_sh[2] * in_sh[3]})")
        return False
    return True


def _check_add(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    if len(node.inputs) != 2:
        errors.append(f"[HW_CONSTRAINT] {label}: Add expects exactly 2 inputs, got {len(node.inputs)}")
        return False
    ok = True
    init_names = {t.name for t in graph.initializers}
    a, b = node.inputs
    if a in init_names or b in init_names:
        errors.append(f"[MAPPING_GAP] {label}: Add with unfused initializer input is not lowered in codegen")
        ok = False
    sh_a = graph.value_shapes.get(a, [])
    sh_b = graph.value_shapes.get(b, [])
    if sh_a and sh_b and sh_a != sh_b:
        errors.append(f"[HW_CONSTRAINT] {label}: broadcasting Add ({sh_a} vs {sh_b}) is not lowered in codegen")
        ok = False
    return ok


def _check_flatten(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    axis = int(node.attrs.get("axis", 1))
    if axis != 1:
        errors.append(f"[HW_CONSTRAINT] {label}: Flatten axis={axis} unsupported (expected axis=1)")
        return False
    return True


def _check_clip(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    errors.append(f"[MAPPING_GAP] {label}: Clip was not canonicalized to Relu (only Clip(min=0, max=+inf) is lowered)")
    return False


def _check_pad(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    errors.append(f"[MAPPING_GAP] {label}: Pad could not be folded into a downstream Conv (only zero constant spatial Pad folds)")
    return False


def _check_matmul(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    label: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    if len(node.inputs) == 2:
        init_names = {t.name for t in graph.initializers}
        if node.inputs[1] not in init_names:
            errors.append(f"[OPS_ONLY] {label}: activation x activation MatMul (RHS '{node.inputs[1]}' is not an initializer) is ops_only and not lowered in codegen")
            return False
    return True


_CONSTRAINT_CHECKERS = {
    "Concat": _check_concat,
    "Conv": _check_conv,
    "MaxPool": _check_pool,
    "AveragePool": _check_pool,
    "GlobalAveragePool": _check_global_pool,
    "GlobalMaxPool": _check_global_pool,
    "Add": _check_add,
    "Flatten": _check_flatten,
    "Clip": _check_clip,
    "Pad": _check_pad,
    "MatMul": _check_matmul,
}


def _check_node_constraints(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    """Validate operator attributes & backend/hardware constraints."""
    checker = _CONSTRAINT_CHECKERS.get(node.op)
    if checker is None:
        return True
    label = f"{node.op} ({node.name or f'node#{node.id}'})"
    return checker(node, graph, engine, label, errors, warnings)


def check_graph(graph: SpinalIrGraph, engine: str = "folded") -> CheckReport:
    """Validate a SpinalIrGraph against OP_REGISTRY and target engine constraints."""
    norm_engine = "dataflow" if engine.lower().startswith("dataflow") else "folded"
    all_nodes = list(_iter_all_nodes(graph))

    op_counts: Counter[Tuple[str, str]] = Counter()
    errors: List[str] = []
    warnings: List[str] = list(graph.warnings)
    engine_issues: Dict[Tuple[str, str], bool] = {}

    for inp in graph.inputs:
        if len(inp.shape) >= 2 and inp.shape[0] != 1:
            errors.append(
                f"[HW_CONSTRAINT] Graph input '{inp.name}' shape={inp.shape} requires static batch size 1"
            )

    for node in all_nodes:
        domain = node.domain or "ai.onnx"
        key = (domain, node.op)
        op_counts[key] += 1
        mapping = lookup_op(node.op, domain)

        eng_ok = mapping.dataflow if norm_engine == "dataflow" else mapping.folded
        if mapping.status in (OpStatus.UNSUPPORTED, OpStatus.OPS_ONLY):
            engine_issues[key] = True
            eng_ok = False
        elif not eng_ok:
            engine_issues[key] = True
            errors.append(f"[ENGINE_LIMIT] {domain}:{node.op} ({node.name or f'node#{node.id}'}) is not supported on engine '{norm_engine}'")

        node_ok = _check_node_constraints(node, graph, norm_engine, errors, warnings)
        if not node_ok:
            engine_issues[key] = True

    op_rows: List[OpUsageRow] = []
    for (domain, op), count in sorted(op_counts.items(), key=lambda kv: (lookup_op(kv[0][1], kv[0][0]).status.value, kv[0][1])):
        mapping = lookup_op(op, domain)
        eng_ok = not engine_issues.get((domain, op), False)
        if mapping.status == OpStatus.UNSUPPORTED:
            errors.append(f"[OP_MISSING] Unsupported op: {domain}:{op} (x{count})" + (f" - {mapping.note}" if mapping.note else ""))
        elif mapping.status == OpStatus.OPS_ONLY:
            errors.append(f"[OPS_ONLY] Not yet exposed in LayerSpec/{norm_engine}: {domain}:{op} (x{count})" + (f" - {mapping.note}" if mapping.note else ""))
        op_rows.append(
            OpUsageRow(
                domain=domain,
                op=op,
                count=count,
                status=mapping.status,
                target=mapping.spinal_target,
                engine_ok=eng_ok,
                note=mapping.note,
            )
        )

    return CheckReport(
        model_name=graph.name,
        engine=norm_engine,
        opset_imports=dict(graph.opset_imports),
        num_nodes=len(all_nodes),
        num_initializers=len(graph.initializers),
        weight_bytes=graph.total_weight_bytes(),
        inputs=[(t.name, t.shape, t.dtype) for t in graph.inputs],
        outputs=[(t.name, t.shape, t.dtype) for t in graph.outputs],
        op_rows=op_rows,
        errors=errors,
        warnings=warnings,
    )


def format_report_text(report: CheckReport) -> str:
    lines: List[str] = []
    opset_str = ", ".join(f"{d or 'ai.onnx'}=v{v}" for d, v in report.opset_imports.items()) or "unknown"
    lines.append(f"Model      : {report.model_name}")
    lines.append(f"Engine     : {report.engine}")
    lines.append(f"Opsets     : {opset_str}")
    lines.append(f"Nodes      : {report.num_nodes} | Initializers: {report.num_initializers} ({report.weight_bytes:,} B)")
    if report.inputs:
        lines.append("Inputs     : " + ", ".join(f"{n}{s}:{d}" for n, s, d in report.inputs))
    if report.outputs:
        lines.append("Outputs    : " + ", ".join(f"{n}{s}:{d}" for n, s, d in report.outputs))
    lines.append("")
    lines.append(f"{'Status':<12} {'Op':<24} {'Cnt':>4}  {'SpinalML Target':<26} Note")
    lines.append("-" * 96)
    for r in report.op_rows:
        st = r.status.value.upper()
        op_label = r.op if r.domain == "ai.onnx" else f"{r.domain}:{r.op}"
        lines.append(f"{st:<12} {op_label:<24} {r.count:>4}  {r.target:<26} {r.note}")
    if report.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  [WARN] {w}")
    if report.errors:
        lines.append("")
        lines.append("Blocking issues:")
        for e in report.errors:
            lines.append(f"  [MISS] {e}")
    lines.append("")
    lines.append("Result     : " + ("COMPATIBLE" if report.ok else f"INCOMPATIBLE ({len(report.errors)} issue(s))"))
    return "\n".join(lines)
