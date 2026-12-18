import pytest
import torch

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases


BIAS_ADD_CASES = load_oracle_cases("bias_add")
CUMSUM_CASES = load_oracle_cases("cumsum")
DOT_CASES = load_oracle_cases("dot")


@pytest.mark.parametrize("case", BIAS_ADD_CASES, ids=[c["case_id"] for c in BIAS_ADD_CASES])
def test_bias_add_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    b = decode_tensor(case["inputs"]["b"], dtype_name)  # [1, N]
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    ref_c = (a.to(torch.int64) + b.to(torch.int64)) if dtype_name in INT_SPECS else (a + b)
    assert_oracle_match(
        case["case_id"], rtl_c, ref_c, case["acc_dtype"],
        max_ulp=1, atol=1e-3, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )


@pytest.mark.parametrize("case", CUMSUM_CASES, ids=[c["case_id"] for c in CUMSUM_CASES])
def test_cumsum_matches_pytorch(case):
    dtype_name = case["dtype"]
    inp = decode_tensor(case["inputs"]["in"], dtype_name)
    rtl_out = decode_tensor(case["outputs"]["out"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_out = torch.cumsum(inp.to(torch.int64), dim=0)
        assert_oracle_match(
            case["case_id"], rtl_out, ref_out, case["acc_dtype"],
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["out"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_out = torch.cumsum(inp, dim=0)
        assert_oracle_match(
            case["case_id"], rtl_out, ref_out, case["acc_dtype"],
            max_ulp=2, atol=1e-2, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["out"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")


@pytest.mark.parametrize("case", DOT_CASES, ids=[c["case_id"] for c in DOT_CASES])
def test_dot_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    b = decode_tensor(case["inputs"]["b"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], case["acc_dtype"])
    if dtype_name in INT_SPECS:
        ref_y = torch.dot(a.to(torch.int64), b.to(torch.int64)).reshape(1)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, case["acc_dtype"],
            max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    elif dtype_name in FLOATML_FORMATS:
        ref_y = torch.dot(a, b).reshape(1)
        assert_oracle_match(
            case["case_id"], rtl_y, ref_y, case["acc_dtype"],
            max_ulp=2, atol=1e-2, op_name=case["op"], seed=case.get("seed"),
            rtl_bits=case["outputs"]["y"]["bits"],
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
