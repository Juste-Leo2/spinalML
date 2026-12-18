import pytest
import torch

from oracle_utils import assert_oracle_match, decode_tensor, load_oracle_cases


TRANSPOSE_CASES = load_oracle_cases("transpose")
SLICE_CASES = load_oracle_cases("slice")
CONCAT_CASES = load_oracle_cases("concat")
RESHAPE_CASES = load_oracle_cases("reshape")
FLATTEN_CASES = load_oracle_cases("flatten")
REPACK_CASES = load_oracle_cases("repack")
IM2COL_CASES = load_oracle_cases("im2col")
SEQ2COL_CASES = load_oracle_cases("seq2col")


def _assert_exact_tensor(case, ref):
    dtype_name = case["dtype"]
    rtl_c = decode_tensor(case["outputs"]["c"], dtype_name)
    assert_oracle_match(
        case["case_id"], rtl_c, ref, dtype_name,
        max_ulp=0, atol=0.0, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["c"]["bits"],
    )


@pytest.mark.parametrize("case", TRANSPOSE_CASES, ids=[c["case_id"] for c in TRANSPOSE_CASES])
def test_transpose_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    _assert_exact_tensor(case, a.t().contiguous())


@pytest.mark.parametrize("case", SLICE_CASES, ids=[c["case_id"] for c in SLICE_CASES])
def test_slice_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    p = case["params"]
    axis, start, end = int(p["axis"]), int(p["start"]), int(p["end"])
    ref = a.narrow(axis, start, end - start).contiguous()
    _assert_exact_tensor(case, ref)


@pytest.mark.parametrize("case", CONCAT_CASES, ids=[c["case_id"] for c in CONCAT_CASES])
def test_concat_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    b = decode_tensor(case["inputs"]["b"], case["dtype"])
    axis = int(case["params"]["axis"])
    ref = torch.cat([a, b], dim=axis).contiguous()
    _assert_exact_tensor(case, ref)


@pytest.mark.parametrize("case", RESHAPE_CASES, ids=[c["case_id"] for c in RESHAPE_CASES])
def test_reshape_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    out_shape = tuple(case["outputs"]["c"]["shape"])
    _assert_exact_tensor(case, a.reshape(out_shape).contiguous())


@pytest.mark.parametrize("case", FLATTEN_CASES, ids=[c["case_id"] for c in FLATTEN_CASES])
def test_flatten_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    _assert_exact_tensor(case, a.flatten().contiguous())


@pytest.mark.parametrize("case", REPACK_CASES, ids=[c["case_id"] for c in REPACK_CASES])
def test_repack_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])
    _assert_exact_tensor(case, a.contiguous())


@pytest.mark.parametrize("case", IM2COL_CASES, ids=[c["case_id"] for c in IM2COL_CASES])
def test_im2col_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])  # [H, W, C]
    p = case["params"]
    h, w, c, k = int(p["H"]), int(p["W"]), int(p["C"]), int(p["K"])
    # Unfold H then W: [H_out, W_out, C, K, K] -> permute [H_out, W_out, ky, kx, c] -> [H_out*W_out, K*K*C]
    windows = a.unfold(0, k, 1).unfold(1, k, 1)  # [H_out, W_out, C, ky, kx]
    ref = windows.permute(0, 1, 3, 4, 2).reshape((h - k + 1) * (w - k + 1), k * k * c).contiguous()
    _assert_exact_tensor(case, ref)


@pytest.mark.parametrize("case", SEQ2COL_CASES, ids=[c["case_id"] for c in SEQ2COL_CASES])
def test_seq2col_matches_pytorch(case):
    a = decode_tensor(case["inputs"]["a"], case["dtype"])  # [L, C]
    p = case["params"]
    l, c, k = int(p["L"]), int(p["C"]), int(p["K"])
    # Unfold axis 0: [L_out, C, k] -> permute [L_out, k, c] -> [L_out, K*C]
    windows = a.unfold(0, k, 1)  # [L_out, C, k]
    ref = windows.permute(0, 2, 1).reshape(l - k + 1, k * c).contiguous()
    _assert_exact_tensor(case, ref)
