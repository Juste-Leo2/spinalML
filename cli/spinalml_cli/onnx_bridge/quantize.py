# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Symmetric per-channel INT8 PTQ and flat binary+JSON exporter for FoldedWeightPacker.

Avoids `.npz` on the Python -> Scala handoff: writes a flat little-endian
`weights_raw.bin` plus a compact `params.json` manifest readable directly by
pure-JDK `spinalML.nn.FoldedParamsLoader` (zero JVM dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Matches PostQuantConfig(multBits=18, maxShiftBits=6) signed-safe headroom.
MAX_SCALE_MUL = (1 << 17) - 1
MAX_SHIFT = 63
MIN_SHIFT = 0


@dataclass
class QuantizedLayerEntry:
    layer_idx: int
    weights_int8: np.ndarray     # flat int8 [O * K]
    biases_int32: np.ndarray     # flat int32 [O]
    scale_muls_int32: np.ndarray # flat int32 [O]
    shift: int
    zp_out: int
    in_scale: float
    out_scale: float


def _choose_mul_shift(eff_scales: np.ndarray) -> Tuple[np.ndarray, int]:
    """Encode positive float multipliers as `(scale_muls, shared_shift)` matching HW PostQuant.

    Satisfies: `real_val * eff_scale ~= round(real_val * scale_mul) >> shift`
    with `0 <= shift <= 63` and `0 <= scale_mul <= 2^17 - 1`.
    """
    max_eff = float(np.max(np.abs(eff_scales))) if eff_scales.size else 0.0
    if max_eff <= 0.0:
        return np.zeros(eff_scales.shape, dtype=np.int32), 0

    best_shift = 0
    for s in range(MIN_SHIFT, MAX_SHIFT + 1):
        scaled = max_eff * float(1 << s)
        if scaled <= MAX_SCALE_MUL:
            best_shift = s
        else:
            break

    muls = np.rint(np.clip(eff_scales, 0.0, None) * float(1 << best_shift))
    muls = np.clip(muls, 0, MAX_SCALE_MUL).astype(np.int32)
    return muls, best_shift


def _quantize_layer_fp32_to_i8(
    layer_idx: int,
    w_fp32: np.ndarray,
    b_fp32: Optional[np.ndarray],
    in_scale: float,
    out_scale: Optional[float] = None,
) -> QuantizedLayerEntry:
    """Symmetric per-channel INT8 quantization for a Conv/Linear layer `[O, ...]`."""
    out_c = int(w_fp32.shape[0])
    w_flat_2d = w_fp32.astype(np.float64).reshape(out_c, -1)

    max_abs = np.max(np.abs(w_flat_2d), axis=1)
    w_scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0)
    w_q = np.rint(w_flat_2d / w_scales[:, None])
    w_q = np.clip(w_q, -127, 127).astype(np.int8).reshape(-1)

    if b_fp32 is not None:
        b_arr = b_fp32.astype(np.float64).reshape(out_c)
        acc_scales = in_scale * w_scales
        b_q = np.rint(b_arr / np.where(acc_scales > 1e-15, acc_scales, 1.0))
        b_q = np.clip(b_q, -(1 << 30), (1 << 30) - 1).astype(np.int32)
    else:
        b_q = np.zeros(out_c, dtype=np.int32)

    if out_scale is None:
        # Estimate conservative output scale from worst-case L1 weight sum * typical activation.
        est_acc_max = float(np.max(np.sum(np.abs(w_flat_2d), axis=1) * (in_scale * 64.0) + (np.abs(b_fp32) if b_fp32 is not None else 0.0)))
        out_scale = max(est_acc_max / 127.0, 1e-6)

    eff_scales = (in_scale * w_scales) / max(out_scale, 1e-15)
    muls, shift = _choose_mul_shift(eff_scales)

    return QuantizedLayerEntry(
        layer_idx=layer_idx,
        weights_int8=w_q,
        biases_int32=b_q,
        scale_muls_int32=muls,
        shift=shift,
        zp_out=0,
        in_scale=in_scale,
        out_scale=out_scale,
    )


def calibrate_onnx_activations(
    model_path: Path,
    samples_path: Path,
    layer_output_tensors: Dict[int, str],
) -> Tuple[float, Dict[int, float]]:
    """Measure real activation ranges via ONNX Runtime CPU without modifying the ONNX file.

    `samples_path` points to a `.npy` array containing either one sample `[C, H, W]`
    (or `[K]`) or a batch `[N, C, H, W]` (or `[N, K]`).
    Returns `(input_scale, {layer_idx: out_scale})`.
    """
    import onnx  # type: ignore
    import onnxruntime as ort  # type: ignore

    raw_samples = np.load(str(samples_path)).astype(np.float32)
    model = onnx.load(str(model_path))
    inp_info = model.graph.input[0]
    inp_name = inp_info.name
    expected_rank = len(inp_info.type.tensor_type.shape.dim)

    if raw_samples.ndim == expected_rank - 1:
        samples = raw_samples[None, ...]
    elif raw_samples.ndim == expected_rank:
        samples = raw_samples
    else:
        raise ValueError(
            f"Calibration array shape {list(raw_samples.shape)} incompatible with ONNX input rank {expected_rank}"
        )

    existing_outputs = {o.name for o in model.graph.output}
    target_names: List[str] = []
    for lidx in sorted(layer_output_tensors.keys()):
        t_name = layer_output_tensors[lidx]
        if t_name not in target_names:
            target_names.append(t_name)
        if t_name not in existing_outputs:
            model.graph.output.append(onnx.helper.make_tensor_value_info(t_name, onnx.TensorProto.FLOAT, None))
            existing_outputs.add(t_name)

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    in_max = float(np.max(np.abs(samples)))
    input_scale = max(in_max / 127.0, 1e-6)

    layer_max: Dict[str, float] = {n: 0.0 for n in target_names}
    for i in range(samples.shape[0]):
        outs = sess.run(target_names, {inp_name: samples[i:i + 1]})
        for name, arr in zip(target_names, outs):
            cur = float(np.max(np.abs(arr)))
            if cur > layer_max[name]:
                layer_max[name] = cur

    output_scales = {
        lidx: max(layer_max[t_name] / 127.0, 1e-6)
        for lidx, t_name in layer_output_tensors.items()
    }
    return input_scale, output_scales


def quantize_layers_i8(
    layer_weights: Dict[int, Dict[str, Any]],
    input_scale: float = 1.0 / 32.0,
    output_scales: Optional[Dict[int, float]] = None,
    layer_parents: Optional[Dict[int, Optional[int]]] = None,
    layer_qparams: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[int, QuantizedLayerEntry]:
    """Quantize all Conv/Linear entries emitted by `generate_model_scala` into INT8 params.

    When `layer_parents` is provided ({layer_idx: parent_weighted_layer_idx or None}),
    each layer reads its input scale from its actual graph parent instead of assuming
    a purely sequential chain. Embedded `layer_qparams` extracted from QLinear* nodes
    take precedence over fallback estimates when explicit `output_scales` are absent.
    """
    out_scales = output_scales or {}
    qparams_map = layer_qparams or {}
    result: Dict[int, QuantizedLayerEntry] = {}
    cur_scale = input_scale
    for lidx in sorted(layer_weights.keys()):
        qp = qparams_map.get(lidx, {})
        if "in_scale" in qp:
            in_sc = float(qp["in_scale"])
        elif layer_parents is not None and lidx in layer_parents:
            parent_idx = layer_parents[lidx]
            in_sc = result[parent_idx].out_scale if (parent_idx is not None and parent_idx in result) else input_scale
        else:
            in_sc = cur_scale
        eff_out_sc = out_scales.get(lidx)
        if eff_out_sc is None and "out_scale" in qp:
            eff_out_sc = float(qp["out_scale"])
        entry = layer_weights[lidx]
        w = np.asarray(entry["w"])
        b = np.asarray(entry["b"]) if "b" in entry else None
        q = _quantize_layer_fp32_to_i8(
            layer_idx=lidx,
            w_fp32=w,
            b_fp32=b,
            in_scale=in_sc,
            out_scale=eff_out_sc,
        )
        result[lidx] = q
        cur_scale = q.out_scale
    return result


def write_folded_params_raw(
    out_dir: Path,
    stem: str,
    input_shape: List[int],
    output_shape: List[int],
    quantized: Dict[int, QuantizedLayerEntry],
    input_scale: float,
    output_scale: float,
) -> Tuple[Path, Path]:
    """Write `<stem>.params.json` + `<stem>.weights_raw.bin` (flat little-endian)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_name = f"{stem}.weights_raw.bin"
    raw_path = out_dir / raw_name
    json_path = out_dir / f"{stem}.params.json"

    chunks: List[bytes] = []
    offset = 0
    layers_meta: List[Dict[str, Any]] = []

    def _append_aligned(data: bytes, align: int = 4) -> Tuple[int, int]:
        nonlocal offset
        pad = (-offset) % align
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        start = offset
        chunks.append(data)
        offset += len(data)
        return start, len(data)

    for lidx in sorted(quantized.keys()):
        q = quantized[lidx]
        w_bytes = q.weights_int8.astype("<i1").tobytes()
        b_bytes = q.biases_int32.astype("<i4").tobytes()
        m_bytes = q.scale_muls_int32.astype("<i4").tobytes()

        w_off, _ = _append_aligned(w_bytes, align=4)
        b_off, _ = _append_aligned(b_bytes, align=4)
        m_off, _ = _append_aligned(m_bytes, align=4)

        layers_meta.append({
            "layer_idx": q.layer_idx,
            "w_off": w_off,
            "w_len": int(q.weights_int8.size),
            "b_off": b_off,
            "b_len": int(q.biases_int32.size),
            "m_off": m_off,
            "m_len": int(q.scale_muls_int32.size),
            "shift": int(q.shift),
            "zp_out": int(q.zp_out),
            "in_scale": float(q.in_scale),
            "out_scale": float(q.out_scale),
        })

    raw_path.write_bytes(b"".join(chunks))

    manifest = {
        "format": "spinalml-params/v1",
        "weights_raw": raw_name,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "input_scale": float(input_scale),
        "output_scale": float(output_scale),
        "layers": layers_meta,
    }
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return json_path, raw_path
