# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Explicit ONNX -> SpinalML operator mapping registry (zero ONNX dependency).

Status categories:
- DIRECT      : 1-to-1 match with an existing LayerSpec op.
- FOLDED      : Eliminated / folded offline at import time (0 RTL cost).
- DECOMPOSED  : Lowered into existing LayerSpec / DagGraph ops.
- OPS_ONLY    : Exists in spinalML/ops/ or attention/, not yet exposed as a
                portable LayerSpec across both engines.
- UNSUPPORTED : Known ONNX op not yet implemented in SpinalML.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class OpStatus(str, Enum):
    DIRECT = "direct"
    FOLDED = "folded"
    DECOMPOSED = "decomposed"
    OPS_ONLY = "ops_only"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class OpMapping:
    onnx_op: str
    status: OpStatus
    spinal_target: str
    dataflow: bool = True
    folded: bool = True
    note: str = ""
    domain: str = "ai.onnx"


def _m(
    op: str,
    status: OpStatus,
    target: str,
    dataflow: bool = True,
    folded: bool = True,
    note: str = "",
    domain: str = "ai.onnx",
) -> OpMapping:
    return OpMapping(op, status, target, dataflow, folded, note, domain)


# Single source of truth for SpinalML compatibility with ai.onnx operators.
OP_REGISTRY: Dict[Tuple[str, str], OpMapping] = {
    (m.domain, m.onnx_op): m
    for m in [
        # --- Direct LayerSpec mappings ---
        _m("Conv", OpStatus.DIRECT, "Conv1D / Conv2D", note="1D/2D standard conv; depthwise/group not yet lowered"),
        _m("Gemm", OpStatus.DIRECT, "Linear", note="alpha*A*B' + beta*C"),
        _m("MatMul", OpStatus.DIRECT, "Linear / MatMul", note="Weight-RHS -> Linear; activation-activation is ops_only"),
        _m("Relu", OpStatus.DIRECT, "ReLU"),
        _m("LeakyRelu", OpStatus.DIRECT, "LeakyReLU", note="Quantized shift approximation"),
        _m("Sigmoid", OpStatus.DIRECT, "Sigmoid"),
        _m("Tanh", OpStatus.DIRECT, "Tanh"),
        _m("Softmax", OpStatus.DIRECT, "Softmax"),
        _m("MaxPool", OpStatus.DIRECT, "MaxPool1D / MaxPool2D"),
        _m("AveragePool", OpStatus.DIRECT, "AvgPool1D / AvgPool2D"),
        _m("BatchNormalization", OpStatus.DIRECT, "BatchNorm1D", note="Can also be folded into preceding Conv/Linear"),
        _m("LayerNormalization", OpStatus.DIRECT, "LayerNorm1D"),
        _m("Add", OpStatus.DIRECT, "Add (DagGraph +)"),
        _m("Concat", OpStatus.DIRECT, "Concat", note="axis=0 on both engines; last/channel axis (-1) on GemmFolded only"),
        _m("Flatten", OpStatus.DIRECT, "Flatten"),
        _m("Cast", OpStatus.DIRECT, "Cast"),
        _m("QuantizeLinear", OpStatus.DIRECT, "Cast / Requantize", note="QDQ graph quantization boundary"),
        _m("DequantizeLinear", OpStatus.DIRECT, "Cast / Requantize", note="QDQ graph dequantization boundary"),

        # --- Folded offline / no-op at inference ---
        _m("Identity", OpStatus.FOLDED, "(no-op)", note="Bypassed during lowering"),
        _m("Dropout", OpStatus.FOLDED, "(no-op)", note="Disabled in inference mode"),
        _m("Constant", OpStatus.FOLDED, "(initializer)", note="Stored as static tensor"),
        _m("Pad", OpStatus.FOLDED, "(folded into Conv/Pool)", note="Static constant padding before Conv/Pool"),

        # --- Decomposed into existing LayerSpec ops ---
        _m("GlobalAveragePool", OpStatus.DECOMPOSED, "AvgPool2D/1D(H, W)", note="Pool window = full spatial size"),
        _m("GlobalMaxPool", OpStatus.DECOMPOSED, "MaxPool2D/1D(H, W)", note="Pool window = full spatial size"),
        _m("Clip", OpStatus.DECOMPOSED, "ReLU", note="Clip(min=0, max=None/+inf) canonicalizes to ReLU"),
        _m("QLinearConv", OpStatus.DECOMPOSED, "Conv1D / Conv2D", note="Dequantizes weights/bias and preserves embedded scales"),
        _m("QLinearMatMul", OpStatus.DECOMPOSED, "Linear", note="Dequantizes 2D RHS and preserves embedded scales"),
        _m("QLinearAdd", OpStatus.DECOMPOSED, "Add / Bias", domain="com.microsoft", note="Dequantizes static operand and cascades into bias fusion"),
        _m("QLinearGlobalAveragePool", OpStatus.DECOMPOSED, "GlobalAveragePool", domain="com.microsoft", note="Lowers to canonical GlobalAveragePool"),

        # --- Present in spinalML/ops/ or attention/, not yet universal LayerSpec ---
        _m("Attention", OpStatus.OPS_ONLY, "ClassicalAttention", dataflow=True, folded=False,
           note="Supported in Dataflow; not yet lowered in GemmFolded"),
        _m("Sub", OpStatus.OPS_ONLY, "ops.sub", dataflow=False, folded=False, note="Present in spinalML/ops/sub.scala"),
        _m("Mul", OpStatus.OPS_ONLY, "ops.mul", dataflow=False, folded=False, note="Present in spinalML/ops/mul.scala"),
        _m("Div", OpStatus.OPS_ONLY, "ops.div", dataflow=False, folded=False, note="Present in spinalML/ops/div.scala"),
        _m("Abs", OpStatus.OPS_ONLY, "ops.abs", dataflow=False, folded=False, note="Present in spinalML/ops/abs.scala"),
        _m("Exp", OpStatus.OPS_ONLY, "ops.exp", dataflow=False, folded=False, note="Present in spinalML/ops/exp.scala"),
        _m("Log", OpStatus.OPS_ONLY, "ops.log", dataflow=False, folded=False, note="Present in spinalML/ops/log.scala"),
        _m("Sqrt", OpStatus.OPS_ONLY, "ops.sqrt", dataflow=False, folded=False, note="Present in spinalML/ops/sqrt.scala"),
        _m("Reciprocal", OpStatus.OPS_ONLY, "ops.reciprocal", dataflow=False, folded=False, note="Present in spinalML/ops/reciprocal.scala"),
        _m("CumSum", OpStatus.OPS_ONLY, "ops.cumsum", dataflow=False, folded=False, note="Present in spinalML/ops/cumsum.scala"),
        _m("Transpose", OpStatus.OPS_ONLY, "ops.transpose", dataflow=False, folded=False, note="Present in spinalML/ops/transpose.scala"),
        _m("Reshape", OpStatus.OPS_ONLY, "ops.reshape", dataflow=False, folded=False, note="Present in spinalML/ops/reshape.scala"),
        _m("Squeeze", OpStatus.OPS_ONLY, "ops.reshape (metadata)", dataflow=False, folded=False, note="Usually foldable when static"),
        _m("Unsqueeze", OpStatus.OPS_ONLY, "ops.reshape (metadata)", dataflow=False, folded=False, note="Usually foldable when static"),
        _m("Slice", OpStatus.OPS_ONLY, "ops.slice", dataflow=False, folded=False, note="Present in spinalML/ops/slice.scala"),

        # --- Common unsupported ONNX operators ---
        _m("Gelu", OpStatus.UNSUPPORTED, "-", False, False, "Needs Gelu/Erf LUT or LayerSpec"),
        _m("Silu", OpStatus.UNSUPPORTED, "-", False, False, "Needs elementwise Mul exposed in LayerSpec"),
        _m("HardSwish", OpStatus.UNSUPPORTED, "-", False, False, "Needs elementwise Mul exposed in LayerSpec"),
        _m("Elu", OpStatus.UNSUPPORTED, "-", False, False, "Activation not yet in LayerSpec"),
        _m("PRelu", OpStatus.UNSUPPORTED, "-", False, False, "Per-channel slope activation not yet in LayerSpec"),
        _m("Erf", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Pow", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Split", OpStatus.UNSUPPORTED, "-", False, False, "Needs Slice-based fan-out lowering"),
        _m("Gather", OpStatus.UNSUPPORTED, "-", False, False, "Embedding / indexing table"),
        _m("GatherElements", OpStatus.UNSUPPORTED, "-", False, False),
        _m("GatherND", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ScatterElements", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ScatterND", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Resize", OpStatus.UNSUPPORTED, "-", False, False, "Needed for U-Net / detection decoders"),
        _m("Upsample", OpStatus.UNSUPPORTED, "-", False, False, "Deprecated ONNX op, use Resize"),
        _m("ConvTranspose", OpStatus.UNSUPPORTED, "-", False, False, "Needed for U-Net / decoders"),
        _m("ReduceMean", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ReduceSum", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ReduceMax", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ReduceMin", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Mean", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Sum", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Where", OpStatus.UNSUPPORTED, "-", False, False),
        _m("TopK", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ArgMax", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ArgMin", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Shape", OpStatus.UNSUPPORTED, "-", False, False, "Dynamic shape op"),
        _m("Size", OpStatus.UNSUPPORTED, "-", False, False, "Dynamic shape op"),
        _m("Expand", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Tile", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Range", OpStatus.UNSUPPORTED, "-", False, False),
        _m("OneHot", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Einsum", OpStatus.UNSUPPORTED, "-", False, False),
        _m("NonMaxSuppression", OpStatus.UNSUPPORTED, "-", False, False),
        _m("DepthToSpace", OpStatus.UNSUPPORTED, "-", False, False),
        _m("SpaceToDepth", OpStatus.UNSUPPORTED, "-", False, False),
        _m("InstanceNormalization", OpStatus.UNSUPPORTED, "-", False, False),
        _m("GroupNormalization", OpStatus.UNSUPPORTED, "-", False, False),
        _m("LRN", OpStatus.UNSUPPORTED, "-", False, False),
        _m("ConvInteger", OpStatus.UNSUPPORTED, "-", False, False),
        _m("MatMulInteger", OpStatus.UNSUPPORTED, "-", False, False),
        _m("QLinearAdd", OpStatus.UNSUPPORTED, "-", False, False, "Not yet lowered in canonicalize/codegen"),
        _m("QLinearConcat", OpStatus.UNSUPPORTED, "-", False, False, "Not yet lowered in canonicalize/codegen"),
        _m("HardSigmoid", OpStatus.UNSUPPORTED, "-", False, False, "Not yet lowered in canonicalize/codegen"),
        _m("DynamicQuantizeLinear", OpStatus.UNSUPPORTED, "-", False, False),
        _m("LSTM", OpStatus.UNSUPPORTED, "-", False, False),
        _m("GRU", OpStatus.UNSUPPORTED, "-", False, False),
        _m("RNN", OpStatus.UNSUPPORTED, "-", False, False),
        _m("If", OpStatus.UNSUPPORTED, "-", False, False, "Control flow subgraph"),
        _m("Loop", OpStatus.UNSUPPORTED, "-", False, False, "Control flow subgraph"),
        _m("Scan", OpStatus.UNSUPPORTED, "-", False, False, "Control flow subgraph"),
        _m("Equal", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Greater", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Less", OpStatus.UNSUPPORTED, "-", False, False),
        _m("And", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Or", OpStatus.UNSUPPORTED, "-", False, False),
        _m("Not", OpStatus.UNSUPPORTED, "-", False, False),
    ]
}


def lookup_op(op_type: str, domain: str = "ai.onnx") -> OpMapping:
    norm_domain = domain if domain else "ai.onnx"
    hit = OP_REGISTRY.get((norm_domain, op_type))
    if hit is not None:
        return hit
    return OpMapping(
        onnx_op=op_type,
        status=OpStatus.UNSUPPORTED,
        spinal_target="-",
        dataflow=False,
        folded=False,
        note="Not listed in SpinalML OP_REGISTRY",
        domain=norm_domain,
    )


def registry_summary() -> Dict[str, int]:
    counts: Dict[str, int] = {s.value: 0 for s in OpStatus}
    for m in OP_REGISTRY.values():
        counts[m.status.value] += 1
    return counts


def compute_catalog_coverage(catalog: List[Tuple[str, str]]) -> Dict[str, int]:
    """Compare SpinalML OP_REGISTRY against a live ONNX schema list [(domain, name)]."""
    counts: Dict[str, int] = {s.value: 0 for s in OpStatus}
    counts["catalog_total"] = len(catalog)
    for domain, name in catalog:
        norm = domain if domain else "ai.onnx"
        counts[lookup_op(name, norm).status.value] += 1
    return counts
