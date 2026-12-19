# MNIST-12 ONNX Model

Source: https://huggingface.co/onnxmodelzoo/mnist-12

## File details

- File: `mnist-12.onnx` (26,143 bytes on disk, 24,008 bytes initializers)
- SHA-256: `5C688690F8BACF667D4C2074AF5AD0646CA328D7AB03ECCF944A65B320171BDD`
- Producer / Graph: `CNTK` (`CNTKGraph`), IR v7, opset `ai.onnx` v12
- Nodes: 12
- Input: `Input3` `[1, 1, 28, 28]` (`FLOAT`)
- Output: `Plus214_Output_0` `[1, 10]` (`FLOAT`)

## Verification

Validated with `onnx.checker.check_model` and `onnxruntime` CPU:

```text
python cli/main.py import examples/Mnist-12/mnist-12.onnx --check
```

Current status (see `docs/onnx_canonicalization_contract_2026-12-19.md`):
- Requires canonicalization rules (`const_fold_reshape`, `reshape_to_flatten`, `fuse_conv_bias_add`, `fuse_matmul_bias_add`).
- Both `Conv` 5x5 nodes use `auto_pad='SAME_UPPER'` (`pad=2`).
