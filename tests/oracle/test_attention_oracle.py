import pytest
import torch

from oracle_utils import assert_oracle_match, decode_tensor, load_oracle_cases, quantize_to_floatml


ATTN_CASES = load_oracle_cases("attention")


def _dequant_weight(w_raw: torch.Tensor, weight_dtype: str, act_dtype: str, scales) -> torch.Tensor:
    if weight_dtype == act_dtype:
        return w_raw
    scales_t = torch.tensor(scales, dtype=torch.float32)
    if scales_t.numel() == 1:
        w_f = w_raw.float() * scales_t.item()
    else:
        w_f = w_raw.float() * scales_t.unsqueeze(0)
    w_q, _ = quantize_to_floatml(w_f, act_dtype)
    return w_q


@pytest.mark.parametrize("case", ATTN_CASES, ids=[c["case_id"] for c in ATTN_CASES])
def test_attention_matches_pytorch(case):
    dtype_name = case["dtype"]
    p = case["params"]
    num_heads = int(p["numHeads"])
    embed_dim = int(p["embedDim"])
    head_dim = embed_dim // num_heads
    w_dt = p["weight_dtype"]
    scales = p["weight_scales"]

    x = decode_tensor(case["inputs"]["x"], dtype_name)
    wq = _dequant_weight(decode_tensor(case["inputs"]["wq"], w_dt), w_dt, dtype_name, scales)
    wk = _dequant_weight(decode_tensor(case["inputs"]["wk"], w_dt), w_dt, dtype_name, scales)
    wv = _dequant_weight(decode_tensor(case["inputs"]["wv"], w_dt), w_dt, dtype_name, scales)
    wo = _dequant_weight(decode_tensor(case["inputs"]["wo"], w_dt), w_dt, dtype_name, scales)
    rtl_y = decode_tensor(case["outputs"]["y"], dtype_name)

    # ClassicalAttentionHW intentionally skips the 1/sqrt(headDim) factor (scores feed softmax directly)
    contexts = []
    for h in range(num_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        q_h = x @ wq[:, sl]
        k_h = x @ wk[:, sl]
        v_h = x @ wv[:, sl]
        probs = torch.softmax(q_h @ k_h.t(), dim=-1)
        contexts.append(probs @ v_h)

    ref_y = torch.cat(contexts, dim=-1) @ wo

    if dtype_name == "FP4_E2M1":
        max_ulp, atol = 2, 1.0
    elif dtype_name == "FP8_E5M2":
        max_ulp, atol = 4, 0.5
    elif dtype_name == "FP8_E4M3":
        max_ulp, atol = 4, 0.25
    else:
        max_ulp, atol = 4, 0.05

    assert_oracle_match(
        case["case_id"], rtl_y, ref_y, dtype_name,
        max_ulp=max_ulp, atol=atol, op_name=case["op"], seed=case.get("seed"),
        rtl_bits=case["outputs"]["y"]["bits"],
    )
