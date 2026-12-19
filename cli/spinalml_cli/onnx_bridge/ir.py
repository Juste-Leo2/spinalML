# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Minimal SpinalML intermediate representation (IR) with zero ONNX dependency.

Both the ONNX parser and future Python frontends (PyTorch/Keras/native API)
target this JSON-serializable representation before validation and Scala codegen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


IR_SCHEMA_VERSION = 1


@dataclass
class SpinalIrTensor:
    """Metadata for a graph input, output, value_info, or initializer tensor."""

    name: str
    shape: List[int]
    dtype: str
    byte_size: int = 0
    is_initializer: bool = False


@dataclass
class SpinalIrNode:
    """Single operator node in topological order."""

    id: int
    name: str
    op: str
    domain: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)
    out_shapes: Dict[str, List[int]] = field(default_factory=dict)
    out_dtypes: Dict[str, str] = field(default_factory=dict)
    subgraphs: List["SpinalIrGraph"] = field(default_factory=list)


@dataclass
class SpinalIrGraph:
    """Complete graph extracted from an ONNX model or a Python frontend."""

    name: str
    schema_version: int = IR_SCHEMA_VERSION
    source: str = "onnx"
    opset_imports: Dict[str, int] = field(default_factory=dict)
    inputs: List[SpinalIrTensor] = field(default_factory=list)
    outputs: List[SpinalIrTensor] = field(default_factory=list)
    initializers: List[SpinalIrTensor] = field(default_factory=list)
    nodes: List[SpinalIrNode] = field(default_factory=list)
    value_shapes: Dict[str, List[int]] = field(default_factory=dict)
    value_dtypes: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def total_weight_bytes(self) -> int:
        return sum(t.byte_size for t in self.initializers)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpinalIrGraph":
        def _parse_node(raw: Dict[str, Any]) -> SpinalIrNode:
            return SpinalIrNode(
                id=raw["id"],
                name=raw.get("name", ""),
                op=raw["op"],
                domain=raw.get("domain", "ai.onnx"),
                inputs=list(raw.get("inputs", [])),
                outputs=list(raw.get("outputs", [])),
                attrs=dict(raw.get("attrs", {})),
                out_shapes={k: list(v) for k, v in raw.get("out_shapes", {}).items()},
                out_dtypes=dict(raw.get("out_dtypes", {})),
                subgraphs=[cls.from_dict(sg) for sg in raw.get("subgraphs", [])],
            )

        return cls(
            name=data.get("name", "model"),
            schema_version=data.get("schema_version", IR_SCHEMA_VERSION),
            source=data.get("source", "onnx"),
            opset_imports=dict(data.get("opset_imports", {})),
            inputs=[SpinalIrTensor(**t) for t in data.get("inputs", [])],
            outputs=[SpinalIrTensor(**t) for t in data.get("outputs", [])],
            initializers=[SpinalIrTensor(**t) for t in data.get("initializers", [])],
            nodes=[_parse_node(n) for n in data.get("nodes", [])],
            value_shapes={k: list(v) for k, v in data.get("value_shapes", {}).items()},
            value_dtypes=dict(data.get("value_dtypes", {})),
            warnings=list(data.get("warnings", [])),
        )

    @classmethod
    def load_json(cls, path: Path) -> "SpinalIrGraph":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
