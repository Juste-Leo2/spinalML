# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""ONNX -> SpinalML IR bridge package."""

from .checker import CheckReport, OpUsageRow, check_graph, format_report_text
from .codegen import CodegenResult, generate_model_scala
from .ir import IR_SCHEMA_VERSION, SpinalIrGraph, SpinalIrNode, SpinalIrTensor
from .ops import OP_REGISTRY, OpMapping, OpStatus, compute_catalog_coverage, lookup_op, registry_summary

__all__ = [
    "IR_SCHEMA_VERSION",
    "OP_REGISTRY",
    "CheckReport",
    "CodegenResult",
    "OpMapping",
    "OpStatus",
    "OpUsageRow",
    "SpinalIrGraph",
    "SpinalIrNode",
    "SpinalIrTensor",
    "check_graph",
    "compute_catalog_coverage",
    "format_report_text",
    "generate_model_scala",
    "lookup_op",
    "registry_summary",
]
