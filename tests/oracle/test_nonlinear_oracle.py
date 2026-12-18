import pytest
import torch
import torch.nn.functional as F

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases


LEAKY_RELU_CASES = load_oracle_cases("leaky_relu")
DIV_CASES = load_oracle_cases("div")
EXP_CASES = load_oracle_cases("exp")
LOG_CASES = load_oracle_cases("log")
SQRT_CASES = load_oracle_cases("sqrt")
RSQRT_CASES = load_oracle_cases("rsqrt")
RECIP_CASES = load_oracle_cases("reciprocal")
SIGMOID_CASES = load_oracle_cases("sigmoid")
TANH_CASES = load_oracle_cases("tanh")
SOFTMAX_CASES = load_oracle_cases("softmax")


@pytest.mark.parametrize("case", LEAKY_RELU_CASES, ids=[c["case_id"] for c in LEAKY_RELU_CASES])
def test_leaky_relu_matches_pytorch(case):
    dtype_name = case["dtype"]
    shift = int(case["params"]["shift"])
    x = decode_tensor(case["inputs"]["x"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        x64 = x.to(torch.int64)
        ref_y = torch.where(x64 < 0, x64 >> shift, x64)
        assert_oracle_match(case["case_id"], rtl_y, ref_y, case["acc_dtype"], int_atol=0, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["y"]["bits"])
    else:
        ref_y = F.leaky_relu(x, negative_slope=2.0 ** (-shift))
        assert_oracle_match(case["case_id"], rtl_y, ref_y, case["acc_dtype"], max_ulp=1, atol=1e-4, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["y"]["bits"])


@pytest.mark.parametrize("case", DIV_CASES, ids=[c["case_id"] for c in DIV_CASES])
def test_div_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    b = decode_tensor(case["inputs"]["b"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.div(a.to(torch.int64), b.to(torch.int64), rounding_mode="trunc")
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=0, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = a / b
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=2, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", EXP_CASES, ids=[c["case_id"] for c in EXP_CASES])
def test_exp_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.round(torch.exp(a.to(torch.float64))).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.exp(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=3, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", LOG_CASES, ids=[c["case_id"] for c in LOG_CASES])
def test_log_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.round(torch.log(a.to(torch.float64))).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.log(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=4, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", SQRT_CASES, ids=[c["case_id"] for c in SQRT_CASES])
def test_sqrt_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.round(torch.sqrt(a.to(torch.float64))).to(torch.int64)
        int_tol = 64 if dtype_name == "I16" else 1
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=int_tol, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.sqrt(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=2, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", RSQRT_CASES, ids=[c["case_id"] for c in RSQRT_CASES])
def test_rsqrt_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.round(torch.rsqrt(a.to(torch.float64))).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.rsqrt(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=2, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", RECIP_CASES, ids=[c["case_id"] for c in RECIP_CASES])
def test_reciprocal_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_c = torch.round(torch.reciprocal(a.to(torch.float64))).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.reciprocal(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=2, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", SIGMOID_CASES, ids=[c["case_id"] for c in SIGMOID_CASES])
def test_sigmoid_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        in_scale = float(case["params"]["input_scale"])
        in_zp = int(case["params"]["input_zp"])
        out_zp = -128 if dtype_name == "I8" else 0
        lo, hi = (-128, 127) if dtype_name == "I8" else (0, 255)
        real_x = (a.to(torch.float64) - in_zp) * in_scale
        ref_c = torch.clamp(torch.round(torch.sigmoid(real_x) * 256.0 + out_zp), lo, hi).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.sigmoid(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=4, atol=0.25, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", TANH_CASES, ids=[c["case_id"] for c in TANH_CASES])
def test_tanh_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        in_scale = float(case["params"]["input_scale"])
        in_zp = int(case["params"]["input_zp"])
        out_zp = 0 if dtype_name == "I8" else 128
        lo, hi = (-128, 127) if dtype_name == "I8" else (0, 255)
        real_x = (a.to(torch.float64) - in_zp) * in_scale
        ref_c = torch.clamp(torch.round(torch.tanh(real_x) * 128.0 + out_zp), lo, hi).to(torch.int64)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], int_atol=1, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])
    else:
        ref_c = torch.tanh(a)
        assert_oracle_match(case["case_id"], rtl_c, ref_c, case["acc_dtype"], max_ulp=4, atol=0.35, op_name=case["op"], seed=case.get("seed"), rtl_bits=case["outputs"]["c"]["bits"])


@pytest.mark.parametrize("case", SOFTMAX_CASES, ids=[c["case_id"] for c in SOFTMAX_CASES])
def test_softmax_matches_pytorch(case):
    dtype_name = case["dtype"]
    x = decode_tensor(case["inputs"]["x"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], case["acc_dtype"])
    ref_y = torch.softmax(x, dim=-1)
    assert dtype_name in FLOATML_FORMATS
    assert_oracle_match(
        case["case_id"], rtl_y, ref_y, case["acc_dtype"],
        max_ulp=6, atol=0.25, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["y"]["bits"],
    )
