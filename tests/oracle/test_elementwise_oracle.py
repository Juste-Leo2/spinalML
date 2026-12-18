import pytest
import torch

from oracle_utils import assert_oracle_match, decode_tensor, load_oracle_cases


RELU_CASES = load_oracle_cases("relu")
ADD_CASES = load_oracle_cases("add")


@pytest.mark.parametrize("case", RELU_CASES, ids=[c["case_id"] for c in RELU_CASES])
def test_relu_matches_pytorch(case):
    dtype_name = case["dtype"]
    x = decode_tensor(case["inputs"]["x"], dtype_name)
    rtl_y = decode_tensor(case["outputs"]["y"], case["acc_dtype"])
    ref_y = torch.relu(x)
    assert_oracle_match(
        case["case_id"], rtl_y, ref_y, case["acc_dtype"],
        max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["y"]["bits"],
    )


@pytest.mark.parametrize("case", ADD_CASES, ids=[c["case_id"] for c in ADD_CASES])
def test_add_matches_pytorch(case):
    dtype_name = case["dtype"]
    a = decode_tensor(case["inputs"]["a"], dtype_name)
    b = decode_tensor(case["inputs"]["b"], dtype_name)
    rtl_c = decode_tensor(case["outputs"]["c"], case["acc_dtype"])
    if dtype_name in ("I4", "I8", "I16", "U4", "U8"):
        ref_c = a.to(torch.int64) + b.to(torch.int64)
    else:
        ref_c = a + b
    assert_oracle_match(
        case["case_id"], rtl_c, ref_c, case["acc_dtype"],
        max_ulp=1, atol=1e-3, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )
