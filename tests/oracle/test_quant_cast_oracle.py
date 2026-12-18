import pytest
import torch

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases, quantize_to_floatml


CAST_CASES = load_oracle_cases("cast")
REQUANT_CASES = load_oracle_cases("requantize")


@pytest.mark.parametrize("case", CAST_CASES, ids=[c["case_id"] for c in CAST_CASES])
def test_cast_matches_pytorch(case):
    in_dt = case["dtype"]
    out_dt = case["acc_dtype"]
    lanes = int(case["params"]["lanes"])
    scales = [float(s) for s in case["params"].get("scales", [1.0])]

    a = decode_tensor(case["inputs"]["a"], in_dt)
    rtl_c = decode_tensor(case["outputs"]["c"], out_dt)

    if in_dt in INT_SPECS and out_dt in FLOATML_FORMATS:
        vals = a.to(torch.float32)
        if len(scales) == 1:
            if scales[0] != 1.0:
                sq, _ = quantize_to_floatml(torch.tensor([scales[0]], dtype=torch.float32), out_dt)
                vals_q, _ = quantize_to_floatml(vals, out_dt)
                ref_c = vals_q.to(torch.float32) * sq.to(torch.float32)
            else:
                ref_c = vals
        else:
            # Per-channel beat-indexed scale: beat b applies scales[b] across its lanes
            sq, _ = quantize_to_floatml(torch.tensor(scales, dtype=torch.float32), out_dt)
            vals_q, _ = quantize_to_floatml(vals, out_dt)
            beat_idx = torch.arange(vals.numel()) // lanes
            ref_c = vals_q.to(torch.float32) * sq.to(torch.float32)[beat_idx]
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, out_dt,
            max_ulp=1, atol=1e-3, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif in_dt in FLOATML_FORMATS and out_dt in INT_SPECS:
        w, signed = INT_SPECS[out_dt]
        assert signed
        min_v, max_v = -(1 << (w - 1)), (1 << (w - 1)) - 1
        ref_c = torch.clamp(torch.round(a.to(torch.float64)), min_v, max_v).to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, out_dt,
            int_atol=0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif in_dt in FLOATML_FORMATS and out_dt in FLOATML_FORMATS:
        ref_c = a.to(torch.float32)
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, out_dt,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif in_dt in INT_SPECS and out_dt in INT_SPECS:
        ref_c = a.to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, out_dt,
            int_atol=0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported cast {in_dt} -> {out_dt}")


@pytest.mark.parametrize("case", REQUANT_CASES, ids=[c["case_id"] for c in REQUANT_CASES])
def test_requantize_matches_pytorch(case):
    out_dt = case["acc_dtype"]
    shift = int(case["params"]["shift"])
    w, signed = INT_SPECS[out_dt]
    assert signed
    min_v, max_v = -(1 << (w - 1)), (1 << (w - 1)) - 1

    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    rtl_c = decode_tensor(case["outputs"]["c"], out_dt)
    ref_c = torch.clamp(torch.round(a.to(torch.float64) / (2.0 ** shift)), min_v, max_v).to(torch.int64)
    assert_oracle_match(
        case["case_id"], rtl_c, ref_c, out_dt,
        int_atol=0, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )
