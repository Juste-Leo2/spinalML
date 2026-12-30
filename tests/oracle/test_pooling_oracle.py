import math
import pytest
import torch
import torch.nn.functional as F

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases


MAXPOOL1D_CASES = load_oracle_cases("maxpool1d")
AVGPOOL1D_CASES = load_oracle_cases("avgpool1d")
MAXPOOL2D_CASES = load_oracle_cases("maxpool2d")
AVGPOOL2D_CASES = load_oracle_cases("avgpool2d")


def _rne_div_const(acc: torch.Tensor, denom: int, dtype_name: str) -> torch.Tensor:
    if denom == 1:
        out = acc
    elif (denom & (denom - 1)) == 0:
        shift = int(math.log2(denom))
        q = torch.div(acc, denom, rounding_mode="floor")
        rem = acc - q * denom
        half = 1 << (shift - 1)
        round_up = (rem > half) | ((rem == half) & ((q & 1) != 0))
        out = torch.where(round_up, q + 1, q)
    else:
        q = torch.div(acc, denom, rounding_mode="floor")
        rem = acc - q * denom
        round_up = (2 * rem > denom) | ((2 * rem == denom) & ((q & 1) != 0))
        out = torch.where(round_up, q + 1, q)
    width, signed = INT_SPECS[dtype_name]
    if signed:
        lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    else:
        lo, hi = 0, (1 << width) - 1
    return out.clamp(lo, hi)


def _float_avg_tol(dtype_name: str, win_elems: int):
    # Adder-tree intermediate rounding in low-precision floats causes small diffs vs FP32 F.avg_pool
    if dtype_name == "FP4_E2M1":
        return 2, 0.5
    if win_elems >= 4 and dtype_name == "FP8_E5M2":
        return 4, 0.25
    if win_elems >= 4 and dtype_name == "FP8_E4M3":
        return 2, 0.05
    return 1, 1e-2


@pytest.mark.parametrize("case", MAXPOOL1D_CASES, ids=[c["case_id"] for c in MAXPOOL1D_CASES])
def test_maxpool1d_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    k, stride = int(p["K"]), int(p["stride"])
    a = decode_tensor(case["inputs"]["a"], dtype_name)  # [L, C]
    rtl_c = decode_tensor(case["outputs"]["c"], dtype_name)

    if dtype_name in INT_SPECS:
        wins = a.to(torch.int64).unfold(0, k, stride)  # [L_out, C, K]
        ref = wins.max(dim=-1).values
    else:
        ref = F.max_pool1d(a.t().unsqueeze(0), kernel_size=k, stride=stride).squeeze(0).t().contiguous()

    assert_oracle_match(
        case["case_id"], rtl_c, ref, dtype_name,
        max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )


@pytest.mark.parametrize("case", AVGPOOL1D_CASES, ids=[c["case_id"] for c in AVGPOOL1D_CASES])
def test_avgpool1d_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    k, stride = int(p["K"]), int(p["stride"])
    a = decode_tensor(case["inputs"]["a"], dtype_name)  # [L, C]
    rtl_c = decode_tensor(case["outputs"]["c"], dtype_name)

    if dtype_name in INT_SPECS:
        wins = a.to(torch.int64).unfold(0, k, stride)  # [L_out, C, K]
        ref = _rne_div_const(wins.sum(dim=-1), k, dtype_name)
        assert_oracle_match(
            case["case_id"], rtl_c, ref, dtype_name,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref = F.avg_pool1d(a.t().unsqueeze(0), kernel_size=k, stride=stride).squeeze(0).t().contiguous()
        max_ulp, atol = _float_avg_tol(dtype_name, k)
        assert_oracle_match(
            case["case_id"], rtl_c, ref, dtype_name,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", MAXPOOL2D_CASES, ids=[c["case_id"] for c in MAXPOOL2D_CASES])
def test_maxpool2d_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    k, stride = int(p["K"]), int(p["stride"])
    a = decode_tensor(case["inputs"]["a"], dtype_name)  # [H, W, C]
    rtl_c = decode_tensor(case["outputs"]["c"], dtype_name)

    if dtype_name in INT_SPECS:
        wins = a.to(torch.int64).unfold(0, k, stride).unfold(1, k, stride)  # [H_out, W_out, C, K, K]
        ref = wins.amax(dim=(-2, -1))
    else:
        nchw = a.permute(2, 0, 1).unsqueeze(0)
        ref = F.max_pool2d(nchw, kernel_size=k, stride=stride).squeeze(0).permute(1, 2, 0).contiguous()

    assert_oracle_match(
        case["case_id"], rtl_c, ref, dtype_name,
        max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )


@pytest.mark.parametrize("case", AVGPOOL2D_CASES, ids=[c["case_id"] for c in AVGPOOL2D_CASES])
def test_avgpool2d_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    k, stride = int(p["K"]), int(p["stride"])
    a = decode_tensor(case["inputs"]["a"], dtype_name)  # [H, W, C]
    rtl_c = decode_tensor(case["outputs"]["c"], dtype_name)

    if dtype_name in INT_SPECS:
        wins = a.to(torch.int64).unfold(0, k, stride).unfold(1, k, stride)  # [H_out, W_out, C, K, K]
        ref = _rne_div_const(wins.sum(dim=(-2, -1)), k * k, dtype_name)
        assert_oracle_match(
            case["case_id"], rtl_c, ref, dtype_name,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        nchw = a.permute(2, 0, 1).unsqueeze(0)
        ref = F.avg_pool2d(nchw, kernel_size=k, stride=stride).squeeze(0).permute(1, 2, 0).contiguous()
        max_ulp, atol = _float_avg_tol(dtype_name, k * k)
        assert_oracle_match(
            case["case_id"], rtl_c, ref, dtype_name,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
