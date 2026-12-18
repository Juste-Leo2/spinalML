import pytest
import torch
import torch.nn.functional as F

from oracle_utils import FLOATML_FORMATS, INT_SPECS, assert_oracle_match, decode_tensor, load_oracle_cases


LINEAR_CASES = load_oracle_cases("linear")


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
