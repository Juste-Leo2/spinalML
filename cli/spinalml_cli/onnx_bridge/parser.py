# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Lazy ONNX parser producing a SpinalIrGraph.

This is the ONLY module in onnx_bridge that imports `onnx`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from .ir import SpinalIrGraph, SpinalIrNode, SpinalIrTensor


def _require_onnx():
    try:
        import onnx  # type: ignore
        return onnx
    except ImportError as exc:
        raise RuntimeError(
            "Python package 'onnx' is not installed in this environment. "
            "Run 'spinalml setup' to provision the unified Python environment."
        ) from exc


def get_onnx_catalog() -> List[Tuple[str, str]]:
    """Return all (domain, op_name) schemas exposed by the installed `onnx` package."""
    onnx = _require_onnx()
    return sorted({(s.domain or "ai.onnx", s.name) for s in onnx.defs.get_all_schemas()})


def _elem_type_name(onnx_mod: Any, elem_type: int) -> str:
    try:
        return onnx_mod.TensorProto.DataType.Name(elem_type)
    except Exception:
        return f"UNKNOWN_{elem_type}"


def _elem_byte_size(onnx_mod: Any, elem_type: int) -> int:
    mapping = {
        onnx_mod.TensorProto.FLOAT: 4,
        onnx_mod.TensorProto.DOUBLE: 8,
        onnx_mod.TensorProto.FLOAT16: 2,
        onnx_mod.TensorProto.BFLOAT16: 2,
        onnx_mod.TensorProto.INT8: 1,
        onnx_mod.TensorProto.UINT8: 1,
        onnx_mod.TensorProto.INT16: 2,
        onnx_mod.TensorProto.UINT16: 2,
        onnx_mod.TensorProto.INT32: 4,
        onnx_mod.TensorProto.UINT32: 4,
        onnx_mod.TensorProto.INT64: 8,
        onnx_mod.TensorProto.UINT64: 8,
        onnx_mod.TensorProto.BOOL: 1,
    }
    for attr_name, size in (
        ("FLOAT8E4M3FN", 1),
        ("FLOAT8E4M3FNUZ", 1),
        ("FLOAT8E5M2", 1),
        ("FLOAT8E5M2FNUZ", 1),
    ):
        if hasattr(onnx_mod.TensorProto, attr_name):
            mapping[getattr(onnx_mod.TensorProto, attr_name)] = size
    return mapping.get(elem_type, 0)


def _extract_value_info(onnx_mod: Any, vi: Any) -> SpinalIrTensor:
    tt = vi.type.tensor_type
    dims: List[int] = []
    if tt.HasField("shape"):
        for d in tt.shape.dim:
            if d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            else:
                dims.append(-1)
    dtype = _elem_type_name(onnx_mod, tt.elem_type) if tt.elem_type else "UNKNOWN"
    return SpinalIrTensor(name=vi.name, shape=dims, dtype=dtype, byte_size=0, is_initializer=False)


def _extract_initializer(onnx_mod: Any, init: Any) -> SpinalIrTensor:
    dims = [int(d) for d in init.dims]
    dtype = _elem_type_name(onnx_mod, init.data_type)
    elems = 1
    for d in dims:
        elems *= max(d, 0)
    byte_size = len(init.raw_data) if init.raw_data else elems * _elem_byte_size(onnx_mod, init.data_type)
    return SpinalIrTensor(name=init.name, shape=dims, dtype=dtype, byte_size=byte_size, is_initializer=True)


def _extract_attr(onnx_mod: Any, attr: Any) -> Tuple[Any, List[SpinalIrGraph]]:
    at = onnx_mod.AttributeProto
    if attr.type == at.INT:
        return int(attr.i), []
    if attr.type == at.FLOAT:
        return float(attr.f), []
    if attr.type == at.STRING:
        return attr.s.decode("utf-8", errors="replace"), []
    if attr.type == at.INTS:
        return [int(v) for v in attr.ints], []
    if attr.type == at.FLOATS:
        return [float(v) for v in attr.floats], []
    if attr.type == at.STRINGS:
        return [v.decode("utf-8", errors="replace") for v in attr.strings], []
    if attr.type == at.TENSOR:
        t = _extract_initializer(onnx_mod, attr.t)
        return {"tensor_shape": t.shape, "tensor_dtype": t.dtype, "byte_size": t.byte_size}, []
    if attr.type == at.GRAPH:
        sg = _parse_graph(onnx_mod, attr.g, opset_imports={}, warnings=[])
        return {"subgraph": sg.name}, [sg]
    if attr.type == at.GRAPHS:
        sgs = [_parse_graph(onnx_mod, g, opset_imports={}, warnings=[]) for g in attr.graphs]
        return {"subgraphs": [sg.name for sg in sgs]}, sgs
    return f"<{at.AttributeType.Name(attr.type)}>", []


def _parse_graph(
    onnx_mod: Any,
    graph: Any,
    opset_imports: Dict[str, int],
    warnings: List[str],
) -> SpinalIrGraph:
    value_shapes: Dict[str, List[int]] = {}
    value_dtypes: Dict[str, str] = {}

    init_list: List[SpinalIrTensor] = []
    init_names = set()
    for init in graph.initializer:
        t = _extract_initializer(onnx_mod, init)
        init_list.append(t)
        init_names.add(t.name)
        value_shapes[t.name] = t.shape
        value_dtypes[t.name] = t.dtype

    inputs: List[SpinalIrTensor] = []
    for vi in graph.input:
        if vi.name in init_names:
            continue
        t = _extract_value_info(onnx_mod, vi)
        inputs.append(t)
        value_shapes[t.name] = t.shape
        value_dtypes[t.name] = t.dtype

    for vi in graph.value_info:
        t = _extract_value_info(onnx_mod, vi)
        value_shapes[t.name] = t.shape
        value_dtypes[t.name] = t.dtype

    outputs: List[SpinalIrTensor] = []
    for vi in graph.output:
        t = _extract_value_info(onnx_mod, vi)
        outputs.append(t)
        value_shapes[t.name] = t.shape
        value_dtypes[t.name] = t.dtype

    nodes: List[SpinalIrNode] = []
    for idx, node in enumerate(graph.node):
        attrs: Dict[str, Any] = {}
        subgraphs: List[SpinalIrGraph] = []
        for attr in node.attribute:
            val, sgs = _extract_attr(onnx_mod, attr)
            attrs[attr.name] = val
            subgraphs.extend(sgs)
        out_names = list(node.output)
        out_shapes = {n: value_shapes[n] for n in out_names if n in value_shapes}
        out_dtypes = {n: value_dtypes[n] for n in out_names if n in value_dtypes}
        nodes.append(
            SpinalIrNode(
                id=idx,
                name=node.name,
                op=node.op_type,
                domain=node.domain or "ai.onnx",
                inputs=list(node.input),
                outputs=out_names,
                attrs=attrs,
                out_shapes=out_shapes,
                out_dtypes=out_dtypes,
                subgraphs=subgraphs,
            )
        )

    return SpinalIrGraph(
        name=graph.name or "model",
        source="onnx",
        opset_imports=opset_imports,
        inputs=inputs,
        outputs=outputs,
        initializers=init_list,
        nodes=nodes,
        value_shapes=value_shapes,
        value_dtypes=value_dtypes,
        warnings=warnings,
    )


def parse_onnx_file(path: Path, run_shape_inference: bool = True) -> SpinalIrGraph:
    """Load an ONNX file and convert its structure to a SpinalIrGraph."""
    onnx = _require_onnx()
    model = onnx.load(str(path), load_external_data=False)
    warnings: List[str] = []

    if run_shape_inference:
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception as exc:
            warnings.append(f"shape_inference failed (continuing with raw shapes): {exc}")

    opsets = {(imp.domain or "ai.onnx"): int(imp.version) for imp in model.opset_import}
    return _parse_graph(onnx, model.graph, opset_imports=opsets, warnings=warnings)


def extract_onnx_weights(path: Path) -> Dict[str, Any]:
    """Load initializer tensors and Constant node payloads as a {name: numpy.ndarray} dict."""
    onnx = _require_onnx()
    import numpy as np  # type: ignore
    from onnx import numpy_helper  # type: ignore

    model = onnx.load(str(path), load_external_data=True)
    weights: Dict[str, Any] = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        out_name = node.output[0]
        if out_name in weights:
            continue
        for attr in node.attribute:
            if attr.name == "value":
                weights[out_name] = numpy_helper.to_array(attr.t)
                break
            if attr.name == "value_float":
                weights[out_name] = np.array(attr.f, dtype=np.float32)
                break
            if attr.name == "value_int":
                weights[out_name] = np.array(attr.i, dtype=np.int64)
                break
            if attr.name == "value_floats":
                weights[out_name] = np.array(list(attr.floats), dtype=np.float32)
                break
            if attr.name == "value_ints":
                weights[out_name] = np.array(list(attr.ints), dtype=np.int64)
                break
    return weights
