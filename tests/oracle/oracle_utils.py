import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SESSION_METRICS: List[Dict[str, Any]] = []

FLOATML_FORMATS: Dict[str, Tuple[int, int]] = {
    "FP4_E2M1": (2, 1),
    "FP8_E4M3": (4, 3),
    "FP8_E5M2": (5, 2),
    "BF16": (8, 7),
}

INT_SPECS: Dict[str, Tuple[int, bool]] = {
    "I4": (4, True),
    "I8": (8, True),
    "I16": (16, True),
    "I32": (32, True),
    "U4": (4, False),
    "U8": (8, False),
    "U32": (32, False),
}


def get_oracle_dir() -> Path:
    env_dir = os.environ.get("SPINALML_ORACLE_DIR")
    if env_dir:
        return Path(env_dir)
    return PROJECT_ROOT / "out" / "oracle"


def get_reports_dir() -> Path:
    env_dir = os.environ.get("SPINALML_ORACLE_REPORTS_DIR")
    if env_dir:
        return Path(env_dir)
    return PROJECT_ROOT / "out" / "oracle_reports"


def is_strict_mode() -> bool:
    return os.environ.get("SPINALML_ORACLE_STRICT", "0").strip().lower() in ("1", "true", "yes")


def reset_metrics() -> None:
    _SESSION_METRICS.clear()


def load_oracle_cases(op: Optional[str] = None) -> List[Dict[str, Any]]:
    oracle_dir = get_oracle_dir()
    if not oracle_dir.exists():
        return []
    cases: List[Dict[str, Any]] = []
    for path in sorted(oracle_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if op is None or data.get("op") == op:
            data["_path"] = str(path)
            cases.append(data)
    return cases


def _floatml_decode_scalar(code: int, exp_bits: int, mant_bits: int) -> float:
    sign = (code >> (exp_bits + mant_bits)) & 1
    exp = (code >> mant_bits) & ((1 << exp_bits) - 1)
    mant = code & ((1 << mant_bits) - 1)
    exp_max = (1 << exp_bits) - 1
    bias = (1 << (exp_bits - 1)) - 1
    if exp == 0:
        return -0.0 if sign else 0.0
    if exp == exp_max:
        if exp_bits == 4 and mant_bits == 3:
            if mant == (1 << mant_bits) - 1:
                return float("nan")
        else:
            if mant != 0:
                return float("nan")
            return float("-inf") if sign else float("inf")
    val = (1.0 + mant / float(1 << mant_bits)) * math.ldexp(1.0, exp - bias)
    return -val if sign else val


def _floatml_encode_scalar(y: float, exp_bits: int, mant_bits: int) -> int:
    if math.isnan(y):
        if exp_bits == 4 and mant_bits == 3:
            return (15 << mant_bits) | ((1 << mant_bits) - 1)
        return (((1 << exp_bits) - 1) << mant_bits) | 1
    exp_max = (1 << exp_bits) - 1
    is_e4m3 = (exp_bits == 4 and mant_bits == 3)
    sat_exp, sat_mant = (15, 6) if is_e4m3 else (exp_max, 0)
    sign = 1 if math.copysign(1.0, y) < 0 else 0
    if math.isinf(y):
        return (sign << (exp_bits + mant_bits)) | (sat_exp << mant_bits) | sat_mant
    if y == 0.0:
        return 0
    abs_y = abs(y)
    bias = (1 << (exp_bits - 1)) - 1
    exp = math.floor(math.log2(abs_y))
    mant = (abs_y / math.ldexp(1.0, exp)) - 1.0
    exp_enc = exp + bias
    mant_enc = int(round(mant * (1 << mant_bits)))  # Python round() is round-half-to-even (RNE)
    if mant_enc == (1 << mant_bits):
        mant_enc = 0
        exp_enc += 1
    needs_sat = (exp_enc > exp_max or (exp_enc == exp_max and mant_enc == (1 << mant_bits) - 1)) if is_e4m3 else (exp_enc >= exp_max)
    if needs_sat:
        exp_enc, mant_enc = sat_exp, sat_mant
    elif exp_enc <= 0:
        exp_enc, mant_enc = 0, 0
    return (sign << (exp_bits + mant_bits)) | (exp_enc << mant_bits) | mant_enc


def decode_tensor(spec: Dict[str, Any], dtype_name: str) -> torch.Tensor:
    shape = tuple(spec["shape"])
    bits = spec["bits"]
    if dtype_name in INT_SPECS:
        w, signed = INT_SPECS[dtype_name]
        mask = (1 << w) - 1
        if signed:
            sign_bit = 1 << (w - 1)
            vals = [(b & mask) - (1 << w) if (b & sign_bit) else (b & mask) for b in bits]
            out_dt = torch.int8 if w <= 8 else (torch.int16 if w <= 16 else torch.int32)
            return torch.tensor(vals, dtype=out_dt).reshape(shape)
        vals = [b & mask for b in bits]
        out_dt = torch.uint8 if w <= 8 else torch.int64
        return torch.tensor(vals, dtype=out_dt).reshape(shape)
    if dtype_name == "BF16":
        arr = np.array(bits, dtype=np.uint16).view(np.int16)
        return torch.from_numpy(arr.copy()).view(torch.bfloat16).reshape(shape)
    if dtype_name in FLOATML_FORMATS:
        exp_b, mant_b = FLOATML_FORMATS[dtype_name]
        vals = [_floatml_decode_scalar(int(b), exp_b, mant_b) for b in bits]
        return torch.tensor(vals, dtype=torch.float32).reshape(shape)
    raise ValueError(f"Unsupported oracle dtype: {dtype_name}")


def quantize_to_floatml(t: torch.Tensor, dtype_name: str) -> Tuple[torch.Tensor, List[int]]:
    if dtype_name == "BF16":
        tq = t.to(torch.bfloat16)
        bits = (tq.contiguous().reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF).tolist()
        return tq, [int(b) for b in bits]
    exp_b, mant_b = FLOATML_FORMATS[dtype_name]
    flat = t.detach().cpu().to(torch.float64).reshape(-1).tolist()
    bits = [_floatml_encode_scalar(float(v), exp_b, mant_b) for v in flat]
    decoded = [_floatml_decode_scalar(b, exp_b, mant_b) for b in bits]
    return torch.tensor(decoded, dtype=torch.float32).reshape(t.shape), bits


def floatml_ulp_diff(bits_a: List[int], bits_b: List[int], exp_bits: int, mant_bits: int) -> torch.Tensor:
    sign_shift = exp_bits + mant_bits
    mag_mask = (1 << sign_shift) - 1

    def to_ordered(code: int) -> int:
        exp = (code >> mant_bits) & ((1 << exp_bits) - 1)
        if exp == 0:
            return 1 << sign_shift  # FTZ +0.0 and -0.0 share ordered zero
        sign = (code >> sign_shift) & 1
        mag = code & mag_mask
        base = 1 << sign_shift
        return (base - mag) if sign else (base + mag)

    diffs = [abs(to_ordered(int(a)) - to_ordered(int(b))) for a, b in zip(bits_a, bits_b)]
    return torch.tensor(diffs, dtype=torch.int32)


def _tensor_raw_bits(t: torch.Tensor, dtype_name: str) -> List[int]:
    flat = t.detach().cpu().contiguous().reshape(-1)
    if dtype_name in INT_SPECS:
        w, _ = INT_SPECS[dtype_name]
        mask = (1 << w) - 1
        return [int(v) & mask for v in flat.to(torch.int64).tolist()]
    if dtype_name == "BF16":
        return [int(v) & 0xFFFF for v in flat.view(torch.int16).to(torch.int32).tolist()]
    exp_b, mant_b = FLOATML_FORMATS[dtype_name]
    return [_floatml_encode_scalar(float(v), exp_b, mant_b) for v in flat.to(torch.float64).tolist()]


def _format_hex(code: int, dtype_name: str) -> str:
    if dtype_name in INT_SPECS:
        w, _ = INT_SPECS[dtype_name]
    else:
        exp_b, mant_b = FLOATML_FORMATS[dtype_name]
        w = 1 + exp_b + mant_b
    nibbles = max(1, (w + 3) // 4)
    return f"0x{code:0{nibbles}x}"


def compute_case_metrics(
    case_id: str,
    op_name: str,
    rtl: torch.Tensor,
    ref: torch.Tensor,
    dtype_name: str,
    passed: bool,
    tolerance: str,
    seed: Optional[int] = None,
    rtl_bits: Optional[List[int]] = None,
    ref_bits: Optional[List[int]] = None,
) -> Dict[str, Any]:
    rtl_flat = rtl.detach().cpu().reshape(-1)
    ref_flat = ref.detach().cpu().reshape(-1)
    total = int(ref_flat.numel())

    rtl_raw = rtl_bits if rtl_bits is not None else _tensor_raw_bits(rtl_flat, dtype_name)
    ref_raw = ref_bits if ref_bits is not None else _tensor_raw_bits(ref_flat, dtype_name)

    rtl_f = rtl_flat.to(torch.float64)
    ref_f = ref_flat.to(torch.float64)
    abs_err = (rtl_f - ref_f).abs()

    if dtype_name in INT_SPECS:
        w, signed = INT_SPECS[dtype_name]
        exact_bits = sum(1 for a, b in zip(rtl_raw, ref_raw) if a == b)
        exact_numeric = int((rtl_flat.to(torch.int64) == ref_flat.to(torch.int64)).sum().item())
        ulp_tensor = torch.zeros(total, dtype=torch.int32)
        max_ulp = 0
        mean_ulp = 0.0
        full_scale = float((1 << (w - 1)) - 1) if signed else float((1 << w) - 1)
        mae = float(abs_err.mean().item()) if total > 0 else 0.0
        mae_pct_fs: Optional[float] = (mae / full_scale) * 100.0 if (total > 0 and full_scale > 0) else 0.0
        mape_pct: Optional[float] = None
    elif dtype_name in FLOATML_FORMATS:
        exp_b, mant_b = FLOATML_FORMATS[dtype_name]
        exact_bits = sum(1 for a, b in zip(rtl_raw, ref_raw) if a == b)
        ulp_tensor = floatml_ulp_diff(rtl_raw, ref_raw, exp_b, mant_b)
        exact_numeric = int((ulp_tensor == 0).sum().item())
        max_ulp = int(ulp_tensor.max().item()) if total > 0 else 0
        mean_ulp = float(ulp_tensor.to(torch.float64).mean().item()) if total > 0 else 0.0
        mae = float(abs_err.mean().item()) if total > 0 else 0.0
        mae_pct_fs = None
        nonzero = ref_f != 0.0
        mape_pct = float((abs_err[nonzero] / ref_f[nonzero].abs()).mean().item() * 100.0) if nonzero.any() else None
    else:
        raise ValueError(f"Unsupported metrics dtype: {dtype_name}")

    max_abs = float(abs_err.max().item()) if total > 0 else 0.0
    mse = float((abs_err ** 2).mean().item()) if total > 0 else 0.0
    rmse = math.sqrt(mse)
    var_ref = float(torch.var(ref_f, unbiased=False).item()) if total > 0 else 0.0
    nmse = (0.0 if mse < 1e-12 else 999.99) if var_ref < 1e-12 else (mse / var_ref)
    norm_prod = float(torch.linalg.norm(rtl_f).item() * torch.linalg.norm(ref_f).item()) if total > 0 else 0.0
    cosine = 1.0 if (total > 0 and norm_prod == 0.0 and mse == 0.0) else (
        0.0 if norm_prod < 1e-12 else float(torch.dot(rtl_f, ref_f).item() / norm_prod)
    )

    worst_mismatches: List[Dict[str, Any]] = []
    if total > 0 and (exact_numeric < total or exact_bits < total):
        scores = ulp_tensor.to(torch.float64) * 1e6 + abs_err + torch.tensor(
            [1e-12 if a != b else 0.0 for a, b in zip(rtl_raw, ref_raw)], dtype=torch.float64
        )
        top_k = min(5, total)
        for idx in torch.topk(scores, top_k).indices.tolist():
            if rtl_raw[idx] != ref_raw[idx] or int(ulp_tensor[idx].item()) > 0 or float(abs_err[idx].item()) > 0.0:
                worst_mismatches.append({
                    "idx": int(idx),
                    "rtl": float(rtl_f[idx].item()) if dtype_name in FLOATML_FORMATS else int(rtl_flat[idx].item()),
                    "ref": float(ref_f[idx].item()) if dtype_name in FLOATML_FORMATS else int(ref_flat[idx].item()),
                    "rtl_hex": _format_hex(rtl_raw[idx], dtype_name),
                    "ref_hex": _format_hex(ref_raw[idx], dtype_name),
                    "ulp": int(ulp_tensor[idx].item()),
                    "abs_err": float(abs_err[idx].item()),
                })

    return {
        "case_id": case_id,
        "op": op_name,
        "dtype": dtype_name,
        "seed": seed,
        "status": "PASS" if passed else "FAIL",
        "tolerance": tolerance,
        "total": total,
        "exact_numeric": exact_numeric,
        "exact_bits": exact_bits,
        "exact_pct": (exact_numeric / total * 100.0) if total > 0 else 100.0,
        "max_ulp": max_ulp,
        "mean_ulp": mean_ulp,
        "max_abs": max_abs,
        "mae": mae,
        "mae_pct_fs": mae_pct_fs,
        "mape_pct": mape_pct,
        "rmse": rmse,
        "nmse": nmse,
        "cosine": cosine,
        "worst_mismatches": worst_mismatches,
    }


def format_metric_line(m: Dict[str, Any]) -> str:
    err_field = (
        f"MAPE={m['mape_pct']:.4f}%" if m["mape_pct"] is not None else "MAPE=n/a"
    ) if m["dtype"] in FLOATML_FORMATS else (
        f"MAE%FS={m['mae_pct_fs']:.4f}%" if m["mae_pct_fs"] is not None else "MAE%FS=n/a"
    )
    return (
        f"[{m['status']}] {m['case_id']:<26} | op={m['op']:<7} | dtype={m['dtype']:<8} | "
        f"exact={m['exact_numeric']}/{m['total']} ({m['exact_pct']:.1f}%, bits={m['exact_bits']}/{m['total']}) | "
        f"maxULP={m['max_ulp']} meanULP={m['mean_ulp']:.3f} | "
        f"MaxAbs={m['max_abs']:.6g} MAE={m['mae']:.6g} RMSE={m['rmse']:.6g} | "
        f"{err_field} | NMSE={m['nmse']:.6f} | Cos={m['cosine']:.6f} | tol={m['tolerance']}"
    )


def mark_case_xfail(case_id: str, reason: str = "") -> None:
    """Relabel the recorded metric entry for an expected pytest failure as XFAIL."""
    for entry in reversed(_SESSION_METRICS):
        if entry["case_id"] == case_id and entry["status"] == "FAIL":
            entry["status"] = "XFAIL"
            if reason:
                entry["xfail_reason"] = reason
            break


def flush_metrics_reports() -> None:
    if not _SESSION_METRICS:
        return
    reports_dir = get_reports_dir()
    reports_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(_SESSION_METRICS, key=lambda item: item["case_id"])

    lines = [
        f"# SpinalML Oracle Metrics Report (strict={is_strict_mode()}, torch={torch.__version__})",
        "",
    ]
    for m in ordered:
        lines.append(format_metric_line(m))
        for mm in m["worst_mismatches"]:
            lines.append(
                f"    diff idx={mm['idx']}: rtl={mm['rtl']} ({mm['rtl_hex']}) "
                f"vs ref={mm['ref']} ({mm['ref_hex']}) | ulp={mm['ulp']} | abs_err={mm['abs_err']:.6g}"
            )

    (reports_dir / "oracle_metrics.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (reports_dir / "oracle_metrics.json").write_text(
        json.dumps({"strict": is_strict_mode(), "torch_version": torch.__version__, "cases": ordered}, indent=2) + "\n",
        encoding="utf-8",
    )


def assert_oracle_match(
    case_id: str,
    rtl: torch.Tensor,
    ref: torch.Tensor,
    dtype_name: str,
    max_ulp: int = 2,
    atol: float = 1e-2,
    op_name: str = "unknown",
    seed: Optional[int] = None,
    rtl_bits: Optional[List[int]] = None,
    int_atol: int = 0,
) -> Dict[str, Any]:
    assert tuple(rtl.shape) == tuple(ref.shape), (
        f"[{case_id}] shape mismatch: rtl={tuple(rtl.shape)} ref={tuple(ref.shape)}"
    )

    strict = is_strict_mode()
    eff_max_ulp = 0 if strict else max_ulp
    eff_atol = 0.0 if strict else atol
    eff_int_atol = 0 if strict else int_atol
    tol_desc = "exact" if (
        (dtype_name in INT_SPECS and eff_int_atol == 0)
        or (dtype_name in FLOATML_FORMATS and eff_max_ulp == 0 and eff_atol == 0.0)
    ) else (
        f"int_atol={eff_int_atol}" if dtype_name in INT_SPECS else f"max_ulp={eff_max_ulp},atol={eff_atol}"
    )

    if dtype_name in INT_SPECS:
        diff = (rtl.to(torch.int64) - ref.to(torch.int64)).abs()
        passed = bool((diff <= eff_int_atol).all().item())
        metrics = compute_case_metrics(case_id, op_name, rtl, ref, dtype_name, passed, tol_desc, seed=seed, rtl_bits=rtl_bits)
        _SESSION_METRICS.append(metrics)
        if not passed:
            raise AssertionError(
                f"[{case_id}] integer mismatch (max_abs={metrics['max_abs']} allowed={eff_int_atol}, "
                f"exact={metrics['exact_numeric']}/{metrics['total']}): "
                f"rtl={rtl.tolist()} ref={ref.tolist()}"
            )
        return metrics

    if dtype_name in FLOATML_FORMATS:
        ref_q, ref_bits = quantize_to_floatml(ref, dtype_name)
        finite_ok = bool(torch.isfinite(rtl).all() and torch.isfinite(ref_q).all())
        if not finite_ok:
            _SESSION_METRICS.append({
                "case_id": case_id, "op": op_name, "dtype": dtype_name, "seed": seed,
                "status": "FAIL", "tolerance": tol_desc, "total": int(ref.numel()),
                "exact_numeric": 0, "exact_bits": 0, "exact_pct": 0.0,
                "max_ulp": -1, "mean_ulp": float("nan"), "max_abs": float("inf"),
                "mae": float("inf"), "mae_pct_fs": None, "mape_pct": None,
                "rmse": float("inf"), "nmse": float("inf"), "cosine": 0.0, "worst_mismatches": [],
            })
            raise AssertionError(f"[{case_id}] non-finite values: rtl={rtl} ref={ref_q}")

        exp_b, mant_b = FLOATML_FORMATS[dtype_name]
        rtl_raw = rtl_bits if rtl_bits is not None else _tensor_raw_bits(rtl, dtype_name)
        ulp = floatml_ulp_diff(rtl_raw, ref_bits, exp_b, mant_b)
        abs_err = (rtl.float().reshape(-1) - ref_q.float().reshape(-1)).abs()
        passed = bool(((ulp <= eff_max_ulp) | (abs_err <= eff_atol)).all().item())
        metrics = compute_case_metrics(
            case_id, op_name, rtl, ref_q, dtype_name, passed, tol_desc,
            seed=seed, rtl_bits=rtl_raw, ref_bits=ref_bits,
        )
        _SESSION_METRICS.append(metrics)
        if not passed:
            raise AssertionError(
                f"[{case_id}] {dtype_name} mismatch (max_ulp={metrics['max_ulp']} allowed={eff_max_ulp}, "
                f"max_abs={metrics['max_abs']:.6g} allowed={eff_atol}, "
                f"exact={metrics['exact_numeric']}/{metrics['total']}): "
                f"rtl={rtl.float().tolist()} ref={ref_q.float().tolist()}"
            )
        return metrics

    raise ValueError(f"Unsupported assertion dtype: {dtype_name}")
