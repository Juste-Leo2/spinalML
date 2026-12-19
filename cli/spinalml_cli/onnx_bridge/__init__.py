# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""ONNX -> SpinalML IR bridge package."""

from .canonicalize import CANONICALIZE_RULES, CanonicalizeResult, CanonicalizeRule, canonicalize_graph
from .checker import CheckReport, OpUsageRow, check_graph, format_report_text
from .codegen import CodegenResult, generate_model_scala
from .ir import IR_SCHEMA_VERSION, SpinalIrGraph, SpinalIrNode, SpinalIrTensor
from .ops import OP_REGISTRY, OpMapping, OpStatus, compute_catalog_coverage, lookup_op, registry_summary
from .quantize import QuantizedLayerEntry, calibrate_onnx_activations, quantize_layers_i8, write_folded_params_raw

__all__ = [
    "CANONICALIZE_RULES",
    "IR_SCHEMA_VERSION",
    "OP_REGISTRY",
    "CanonicalizeResult",
    "CanonicalizeRule",
    "CheckReport",
    "CodegenResult",
    "OpMapping",
    "OpStatus",
    "OpUsageRow",
    "QuantizedLayerEntry",
    "SpinalIrGraph",
    "SpinalIrNode",
    "SpinalIrTensor",
    "calibrate_onnx_activations",
    "canonicalize_graph",
    "check_graph",
    "compute_catalog_coverage",
    "format_report_text",
    "generate_model_scala",
    "lookup_op",
    "quantize_layers_i8",
    "registry_summary",
    "write_folded_params_raw",
]
