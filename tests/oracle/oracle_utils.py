import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SESSION_METRICS: List[Dict[str, Any]] = []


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


def decode_tensor(spec: Dict[str, Any], dtype_name: str) -> torch.Tensor:
    shape = tuple(spec["shape"])
    bits = spec["bits"]
    if dtype_name == "I8":
        arr = np.array(bits, dtype=np.uint8).view(np.int8)
        return torch.from_numpy(arr.copy()).reshape(shape)
    if dtype_name == "I32":
        arr = np.array(bits, dtype=np.uint32).view(np.int32)
        return torch.from_numpy(arr.copy()).reshape(shape)
    if dtype_name == "BF16":
        arr = np.array(bits, dtype=np.uint16).view(np.int16)
        return torch.from_numpy(arr.copy()).view(torch.bfloat16).reshape(shape)
    raise ValueError(f"Unsupported oracle dtype: {dtype_name}")


def bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    def to_ordered(t: torch.Tensor) -> torch.Tensor:
        raw = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        neg = (raw & 0x8000) != 0
        mag = raw & 0x7FFF
        return torch.where(neg, 0x8000 - mag, 0x8000 + mag)

    return torch.abs(to_ordered(a) - to_ordered(b))


def _raw_hex_values(t: torch.Tensor, dtype_name: str) -> List[str]:
    flat = t.detach().cpu().contiguous().reshape(-1)
    if dtype_name == "I8":
        vals = (flat.to(torch.int32) & 0xFF).tolist()
        return [f"0x{v:02x}" for v in vals]
    if dtype_name == "I32":
        vals = (flat.to(torch.int64) & 0xFFFFFFFF).tolist()
        return [f"0x{v:08x}" for v in vals]
    if dtype_name == "BF16":
        vals = (flat.view(torch.int16).to(torch.int32) & 0xFFFF).tolist()
        return [f"0x{v:04x}" for v in vals]
    return []


def compute_case_metrics(
    case_id: str,
    op_name: str,
    rtl: torch.Tensor,
    ref: torch.Tensor,
    dtype_name: str,
    passed: bool,
    tolerance: str,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    rtl_flat = rtl.detach().cpu().reshape(-1)
    ref_flat = ref.detach().cpu().reshape(-1)
    total = int(ref_flat.numel())

    rtl_f = rtl_flat.to(torch.float64)
    ref_f = ref_flat.to(torch.float64)
    abs_err = (rtl_f - ref_f).abs()

    if dtype_name in ("I8", "I32"):
        exact_bits = int((rtl_flat == ref_flat).sum().item())
        exact_numeric = exact_bits
        ulp_tensor = torch.zeros(total, dtype=torch.int32)
        max_ulp = 0
        mean_ulp = 0.0
        full_scale = 127.0 if dtype_name == "I8" else float((1 << 31) - 1)
        mae = float(abs_err.mean().item()) if total > 0 else 0.0
        mae_pct_fs: Optional[float] = (mae / full_scale) * 100.0 if total > 0 else 0.0
        mape_pct: Optional[float] = None
    elif dtype_name == "BF16":
        rtl_u16 = rtl_flat.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ref_u16 = ref_flat.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        exact_bits = int((rtl_u16 == ref_u16).sum().item())
        ulp_tensor = bf16_ulp_diff(rtl_flat, ref_flat)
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
        rtl_hex = _raw_hex_values(rtl_flat, dtype_name)
        ref_hex = _raw_hex_values(ref_flat, dtype_name)
        scores = ulp_tensor.to(torch.float64) * 1e6 + abs_err + torch.where(
            torch.tensor([a != b for a, b in zip(rtl_hex, ref_hex)], dtype=torch.bool),
            1e-12,
            0.0,
        )
        top_k = min(5, total)
        for idx in torch.topk(scores, top_k).indices.tolist():
            if rtl_hex[idx] != ref_hex[idx] or int(ulp_tensor[idx].item()) > 0 or float(abs_err[idx].item()) > 0.0:
                worst_mismatches.append({
                    "idx": int(idx),
                    "rtl": float(rtl_f[idx].item()) if dtype_name == "BF16" else int(rtl_flat[idx].item()),
                    "ref": float(ref_f[idx].item()) if dtype_name == "BF16" else int(ref_flat[idx].item()),
                    "rtl_hex": rtl_hex[idx],
                    "ref_hex": ref_hex[idx],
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
    ) if m["dtype"] == "BF16" else (
        f"MAE%FS={m['mae_pct_fs']:.4f}%" if m["mae_pct_fs"] is not None else "MAE%FS=n/a"
    )
    return (
        f"[{m['status']}] {m['case_id']:<20} | op={m['op']:<7} | dtype={m['dtype']:<4} | "
        f"exact={m['exact_numeric']}/{m['total']} ({m['exact_pct']:.1f}%, bits={m['exact_bits']}/{m['total']}) | "
        f"maxULP={m['max_ulp']} meanULP={m['mean_ulp']:.3f} | "
        f"MaxAbs={m['max_abs']:.6g} MAE={m['mae']:.6g} RMSE={m['rmse']:.6g} | "
        f"{err_field} | NMSE={m['nmse']:.6f} | Cos={m['cosine']:.6f} | tol={m['tolerance']}"
    )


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
) -> None:
    assert tuple(rtl.shape) == tuple(ref.shape), (
        f"[{case_id}] shape mismatch: rtl={tuple(rtl.shape)} ref={tuple(ref.shape)}"
    )

    strict = is_strict_mode()
    eff_max_ulp = 0 if strict else max_ulp
    eff_atol = 0.0 if strict else atol
    tol_desc = "exact" if (dtype_name in ("I8", "I32") or (eff_max_ulp == 0 and eff_atol == 0.0)) else (
        f"max_ulp={eff_max_ulp},atol={eff_atol}"
    )

    if dtype_name in ("I8", "I32"):
        passed = bool(torch.equal(rtl, ref))
        metrics = compute_case_metrics(case_id, op_name, rtl, ref, dtype_name, passed, tol_desc, seed=seed)
        _SESSION_METRICS.append(metrics)
        if not passed:
            raise AssertionError(
                f"[{case_id}] exact integer mismatch (max_abs={metrics['max_abs']}, "
                f"exact={metrics['exact_numeric']}/{metrics['total']}): "
                f"rtl={rtl.tolist()} ref={ref.tolist()}"
            )
        return

    if dtype_name == "BF16":
        finite_ok = bool(torch.isfinite(rtl).all() and torch.isfinite(ref).all())
        if not finite_ok:
            metrics = {
                "case_id": case_id, "op": op_name, "dtype": dtype_name, "seed": seed,
                "status": "FAIL", "tolerance": tol_desc, "total": int(ref.numel()),
                "exact_numeric": 0, "exact_bits": 0, "exact_pct": 0.0,
                "max_ulp": -1, "mean_ulp": float("nan"), "max_abs": float("inf"),
                "mae": float("inf"), "mae_pct_fs": None, "mape_pct": None,
                "rmse": float("inf"), "nmse": float("inf"), "cosine": 0.0, "worst_mismatches": [],
            }
            _SESSION_METRICS.append(metrics)
            raise AssertionError(f"[{case_id}] non-finite values: rtl={rtl} ref={ref}")

        ulp = bf16_ulp_diff(rtl, ref)
        abs_err = (rtl.float() - ref.float()).abs()
        passed = bool(((ulp <= eff_max_ulp) | (abs_err <= eff_atol)).all().item())
        metrics = compute_case_metrics(case_id, op_name, rtl, ref, dtype_name, passed, tol_desc, seed=seed)
        _SESSION_METRICS.append(metrics)
        if not passed:
            raise AssertionError(
                f"[{case_id}] BF16 mismatch (max_ulp={metrics['max_ulp']} allowed={eff_max_ulp}, "
                f"max_abs={metrics['max_abs']:.6g} allowed={eff_atol}, "
                f"exact={metrics['exact_numeric']}/{metrics['total']}): "
                f"rtl={rtl.float().tolist()} ref={ref.float().tolist()}"
            )
        return

    raise ValueError(f"Unsupported assertion dtype: {dtype_name}")
