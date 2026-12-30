import pytest
import torch
import torch.nn.functional as F

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases


LINEAR_CASES = load_oracle_cases("linear")
MATMUL_CASES = load_oracle_cases("matmul")
CONV1D_CASES = load_oracle_cases("conv1d")
CONV2D_CASES = load_oracle_cases("conv2d")
BATCHNORM_CASES = load_oracle_cases("batchnorm")
LAYERNORM_CASES = load_oracle_cases("layernorm")


def _rne_shift_saturate(acc: torch.Tensor, shift: int, dtype_name: str) -> torch.Tensor:
    if shift <= 0:
        out = acc
    else:
        denom = 1 << shift
        q = torch.div(acc, denom, rounding_mode="floor")
        rem = acc - q * denom
        half = 1 << (shift - 1)
        round_up = (rem > half) | ((rem == half) & ((q & 1) != 0))
        out = torch.where(round_up, q + 1, q)
    width, signed = INT_SPECS[dtype_name]
    lo, hi = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if signed else (0, (1 << width) - 1)
    return out.clamp(lo, hi)


def _float_layer_tol(dtype_name: str, dot_len: int):
    if dtype_name == "FP4_E2M1":
        return 2, 0.5
    if dtype_name == "FP8_E5M2":
        return (4, 0.5) if dot_len >= 6 else ((4, 0.25) if dot_len >= 4 else (2, 0.1))
    if dtype_name == "FP8_E4M3":
        return (4, 0.15) if dot_len >= 4 else (2, 0.05)
    return 2, 1e-2


@pytest.mark.parametrize("case", LINEAR_CASES, ids=[c["case_id"] for c in LINEAR_CASES])
def test_linear_matches_pytorch(case):
    dtype_name = case["dtype"]
    acc_dtype = case["acc_dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    w = decode_tensor(case["inputs"]["w"], dtype_name)  # [K, N]
    b = decode_tensor(case["inputs"]["b"], acc_dtype).squeeze(0)  # [N]
    rtl_y = decode_tensor(case["outputs"]["y"], acc_dtype)

    if dtype_name in INT_SPECS:
        ref_y = a.to(torch.int64) @ w.to(torch.int64) + b.to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_y = F.linear(a, w.t(), b)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=2, atol=1e-2, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", MATMUL_CASES, ids=[c["case_id"] for c in MATMUL_CASES])
def test_matmul_matches_pytorch(case):
    dtype_name = case["dtype"]
    acc_dtype = case["acc_dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)  # [M, K]
    b = decode_tensor(case["inputs"]["b"], dtype_name)  # [K, N]
    rtl_c = decode_tensor(case["outputs"]["c"], acc_dtype)

    if dtype_name in INT_SPECS:
        ref_c = a.to(torch.int64) @ b.to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, acc_dtype,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_c = torch.matmul(a, b)
        max_ulp, atol = _float_layer_tol(dtype_name, int(case["params"]["K"]))
        assert_oracle_match(
            case["case_id"], rtl_c, ref_c, acc_dtype,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["c"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", CONV1D_CASES, ids=[c["case_id"] for c in CONV1D_CASES])
def test_conv1d_matches_pytorch(case):
    dtype_name = case["dtype"]
    acc_dtype = case["acc_dtype"]
    p = case["params"]
    k, in_c, out_c = int(p["K"]), int(p["inC"]), int(p["outC"])
    x = decode_tensor(case["inputs"]["x"], dtype_name)  # [L_in, inC]
    w = decode_tensor(case["inputs"]["w"], dtype_name)  # [K * inC, outC]
    b = decode_tensor(case["inputs"]["b"], acc_dtype).squeeze(0)  # [outC]
    rtl_y = decode_tensor(case["outputs"]["y"], acc_dtype)

    if dtype_name in INT_SPECS:
        x_wins = x.to(torch.int64).unfold(0, k, 1).permute(0, 2, 1).reshape(-1, k * in_c)
        ref_y = x_wins @ w.to(torch.int64) + b.to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        x_ncl = x.t().unsqueeze(0)
        w_oik = w.reshape(k, in_c, out_c).permute(2, 1, 0)
        ref_y = F.conv1d(x_ncl, w_oik, bias=b).squeeze(0).t().contiguous()
        max_ulp, atol = _float_layer_tol(dtype_name, k * in_c)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", CONV2D_CASES, ids=[c["case_id"] for c in CONV2D_CASES])
def test_conv2d_matches_pytorch(case):
    dtype_name = case["dtype"]
    acc_dtype = case["acc_dtype"]
    p = case["params"]
    k, in_c, out_c = int(p["K"]), int(p["inC"]), int(p["outC"])
    x = decode_tensor(case["inputs"]["x"], dtype_name)  # [H, W_in, inC]
    w = decode_tensor(case["inputs"]["w"], dtype_name)  # [K*K*inC, outC]
    b = decode_tensor(case["inputs"]["b"], acc_dtype).squeeze(0)  # [outC]
    rtl_y = decode_tensor(case["outputs"]["y"], acc_dtype)

    if dtype_name in INT_SPECS:
        x_wins = x.to(torch.int64).unfold(0, k, 1).unfold(1, k, 1).permute(0, 1, 3, 4, 2)
        h_out, w_out = x_wins.shape[0], x_wins.shape[1]
        ref_y = (x_wins.reshape(h_out * w_out, k * k * in_c) @ w.to(torch.int64) + b.to(torch.int64)).reshape(h_out, w_out, out_c)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        x_nchw = x.permute(2, 0, 1).unsqueeze(0)
        w_oikk = w.reshape(k, k, in_c, out_c).permute(3, 2, 0, 1)
        ref_y = F.conv2d(x_nchw, w_oikk, bias=b).squeeze(0).permute(1, 2, 0).contiguous()
        max_ulp, atol = _float_layer_tol(dtype_name, k * k * in_c)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, acc_dtype,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", BATCHNORM_CASES, ids=[c["case_id"] for c in BATCHNORM_CASES])
def test_batchnorm_matches_pytorch(case):
    dtype_name = case["dtype"]
    shift = int(case["params"]["shift"])
    x = decode_tensor(case["inputs"]["x"], dtype_name)
    gamma = decode_tensor(case["inputs"]["gamma"], dtype_name)
    beta = decode_tensor(case["inputs"]["beta"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], dtype_name)

    if dtype_name in INT_SPECS:
        acc = x.to(torch.int64) * gamma.to(torch.int64) + beta.to(torch.int64)
        _, signed = INT_SPECS[dtype_name]
        ref_y = _rne_shift_saturate(acc, shift, dtype_name) if signed else acc
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, dtype_name,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_y = x * gamma + beta
        max_ulp = 2 if dtype_name == "FP4_E2M1" else 1
        atol = 0.25 if dtype_name == "FP4_E2M1" else 1e-2
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, dtype_name,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            c,
            marks=pytest.mark.xfail(
                strict=True,
                reason="Known RsqrtOp(I16) PWL segment-0 singularity: [0..255] interpolates from 1/sqrt(1e-9)=31622.77 so rsqrt(1)=31499",
            ),
        )
        if c["case_id"] == "layernorm_i16_c4l3"
        else c
        for c in LAYERNORM_CASES
    ],
    ids=[c["case_id"] for c in LAYERNORM_CASES],
)
def test_layernorm_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    channels = int(p["channels"])
    eps = float(p["eps"])
    x = decode_tensor(case["inputs"]["x"], dtype_name)
    gamma = decode_tensor(case["inputs"]["gamma"], dtype_name)
    beta = decode_tensor(case["inputs"]["beta"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], dtype_name)

    if dtype_name in INT_SPECS:
        ref_y = F.layer_norm(x.float(), (channels,), weight=gamma.float(), bias=beta.float(), eps=eps).round().to(torch.int64)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, dtype_name,
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_y = F.layer_norm(x, (channels,), weight=gamma, bias=beta, eps=eps)
        if dtype_name == "FP4_E2M1":
            max_ulp, atol = 2, 1.0
        elif dtype_name == "FP8_E5M2":
            max_ulp, atol = 4, 0.25
        elif dtype_name == "FP8_E4M3":
            max_ulp, atol = 2, 0.05
        elif (channels & (channels - 1)) != 0:
            # Non-pow2 dataflow LayerNorm multiplies by bf16(1/N) for both mean and variance.
            max_ulp, atol = 4, 0.02
        else:
            max_ulp, atol = 2, 1e-2
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, dtype_name,
            max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
