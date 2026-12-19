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


def _check_node_constraints(
    node: SpinalIrNode,
    graph: SpinalIrGraph,
    engine: str,
    errors: List[str],
    warnings: List[str],
) -> bool:
    """Validate operator attributes & engine-specific constraints."""
    ok = True
    label = f"{node.op} ({node.name or f'node#{node.id}'})"
    if node.op == "Concat":
        axis = node.attrs.get("axis", 0)
        in_shape = graph.value_shapes.get(node.inputs[0], []) if node.inputs else []
        if in_shape:
            rank = len(in_shape)
            eff_axis = rank + axis if axis < 0 else axis
            # ONNX NCHW (rank=4) / NCL (rank=3): axis=1 is channel (maps to SpinalML axis=-1).
            # ONNX rank <= 2: axis=0 or last axis (rank - 1).
            is_ch_axis = (rank in (3, 4) and eff_axis == 1) or (rank == 2 and eff_axis == 1)
            is_axis0 = (eff_axis == 0)
            if is_ch_axis or is_axis0:
                if is_ch_axis and engine == "dataflow":
                    errors.append(f"{label}: Concat on channel/last axis ({axis}) requires engine 'folded' (not 'dataflow')")
                    ok = False
            else:
                expected = "0 or channel (1)" if rank in (3, 4) else f"0 or -1/{rank - 1}"
                errors.append(f"{label}: Concat axis={axis} unsupported for rank {rank} (expected {expected})")
                ok = False
        elif axis not in (0, 1, -1):
            warnings.append(f"{label}: shape unknown, cannot verify Concat axis={axis}")
    elif node.op == "Conv":
        group = node.attrs.get("group", 1)
        if group not in (1, None):
            errors.append(f"{label}: grouped/depthwise Conv (group={group}) is not yet lowered")
            ok = False
        dilations = node.attrs.get("dilations", [])
        if any(d != 1 for d in dilations):
            errors.append(f"{label}: dilated Conv (dilations={dilations}) is not yet lowered")
            ok = False
        ks = node.attrs.get("kernel_shape", [])
        if len(ks) not in (0, 1, 2):
            errors.append(f"{label}: only 1D/2D Conv supported, got kernel_shape={ks}")
            ok = False
        auto_pad = node.attrs.get("auto_pad", "NOTSET")
        pads = node.attrs.get("pads", [])
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            if engine == "dataflow":
                errors.append(f"{label}: auto_pad='{auto_pad}' requires Conv2D padding (supported on engine 'folded' only)")
                ok = False
        elif any(p != 0 for p in pads):
            if engine == "dataflow":
                errors.append(f"{label}: explicit pads={pads} requires Conv2D padding (supported on engine 'folded' only)")
                ok = False
        strides = node.attrs.get("strides", [])
        if any(s != 1 for s in strides):
            warnings.append(f"{label}: strides={strides} not yet exposed in LayerSpec.Conv2D")
    elif node.op == "MatMul":
        if len(node.inputs) == 2:
            init_names = {t.name for t in graph.initializers}
            if node.inputs[1] not in init_names:
                warnings.append(f"{label}: activation x activation MatMul (RHS is not an initializer); requires ops.matmul lowering")
    return ok


def check_graph(graph: SpinalIrGraph, engine: str = "folded") -> CheckReport:
    """Validate a SpinalIrGraph against OP_REGISTRY and target engine constraints."""
    norm_engine = "dataflow" if engine.lower().startswith("dataflow") else "folded"
    all_nodes = list(_iter_all_nodes(graph))

    op_counts: Counter[Tuple[str, str]] = Counter()
    errors: List[str] = []
    warnings: List[str] = list(graph.warnings)
    engine_issues: Dict[Tuple[str, str], bool] = {}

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
            errors.append(f"{domain}:{node.op} ({node.name or f'node#{node.id}'}) is not supported on engine '{norm_engine}'")

        node_ok = _check_node_constraints(node, graph, norm_engine, errors, warnings)
        if not node_ok:
            engine_issues[key] = True

    op_rows: List[OpUsageRow] = []
    for (domain, op), count in sorted(op_counts.items(), key=lambda kv: (lookup_op(kv[0][1], kv[0][0]).status.value, kv[0][1])):
        mapping = lookup_op(op, domain)
        eng_ok = not engine_issues.get((domain, op), False)
        if mapping.status == OpStatus.UNSUPPORTED:
            errors.append(f"Unsupported op: {domain}:{op} (x{count})" + (f" - {mapping.note}" if mapping.note else ""))
        elif mapping.status == OpStatus.OPS_ONLY:
            errors.append(f"Not yet exposed in LayerSpec/{norm_engine}: {domain}:{op} (x{count})" + (f" - {mapping.note}" if mapping.note else ""))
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
