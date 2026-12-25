# SpinalML Operations Reference

Reference of the operations, layers, activations, and poolings available in SpinalML.
High-level APIs (`LayerSpec` / `DagGraph`) and low-level `Tensor[T]` stream ops are listed side by side.

---

## 1. Arithmetic & Element-Wise Ops

| Operation | Syntax | Description |
| :--- | :--- | :--- |
| Add / Sub | `add(a, b)` / `sub(a, b)` | Element-wise addition and subtraction |
| Mul | `mul(a, b)` | Element-wise multiplication |
| Div | `div(a, b)` | Element-wise division (FloatML and integers up to 32 bits) |
| Abs | `abs(a)` | Element-wise absolute value |
| BiasAdd | `bias_add(a, bias)` | Broadcast add of a 1D vector along the last axis |
| ScaleAdd | `scale_add(x, a, b)` | Fused multiply-add `a * x + b` |
| CumSum | `cumsum(a)` | Cumulative sum along the sequence axis |

---

## 2. Non-Linear & Transcendental Functions

| Operation | Syntax | Description |
| :--- | :--- | :--- |
| Exp | `exp(a)` | Exponential `e^x` |
| Log | `log(a, base)` | Natural log or log10 (`x <= 0 -> 0`) |
| Sqrt | `sqrt(a)` | Square root |
| Rsqrt | `rsqrt(a)` | Inverse square root `1 / sqrt(x)` |
| Reciprocal | `reciprocal(a)` | Multiplicative inverse `1 / x` |

---

## 3. Matrix & Attention

| Operation | Syntax | Description |
| :--- | :--- | :--- |
| MatMul | `matmul(a, b)` | Streaming matrix multiplication |
| Dot | `dot(a, b)` | 1D vector dot product |
| ClassicalAttention | `ClassicalAttention(embedDim, numHeads)` | Single- or multi-head attention block (`AttentionCore` underneath) |

---

## 4. Shape, Window & Graph Ops

| Operation | Syntax | Description |
| :--- | :--- | :--- |
| Reshape | `reshape(a, newShape)` | Reinterprets tensor shape (metadata only) |
| Flatten | `Flatten()` / `flatten(a)` | Flattens a tensor to 1D |
| Repack | `Repack(newLanes)` / `repack(a, newLanes)` | Adapts physical streaming width (`lanes`) |
| Slice | `slice(a, start, end)` | Extracts a slice along an axis |
| Concat | `Concat(axis, lanes)` / `concatenate(a, b, axis)` | Joins two tensors along an axis (`DagGraph`: `.concat(other, axis)`) |
| Add (merge) | `Add()` | Element-wise merge of two branches (`DagGraph`: `.add(other)`) |
| Transpose | `transpose(a, perm)` | Permutes tensor axes |
| Seq2Col | `seq2col(a, kernel, stride)` | 1D sliding window extraction |
| Im2Col | `im2col(a, kernel, stride)` | 2D sliding window extraction |

---

## 5. Neural Network Layers

| Layer | Syntax | Description |
| :--- | :--- | :--- |
| Linear | `Linear(inFeatures, outFeatures, ...)` | Fully connected layer (supports `customWeightType`) |
| Conv1D | `Conv1D(inChannels, outChannels, kernelSize, ...)` | 1D convolution |
| Conv2D | `Conv2D(inChannels, outChannels, kernelSize, ...)` | 2D convolution (supports `stride`, `padding`, `customWeightType`) |

---

## 6. Activations, Poolings & Normalizations

| Component | Syntax | Description |
| :--- | :--- | :--- |
| ReLU | `ReLU()` | `max(0, x)` |
| LeakyReLU | `LeakyReLU(shift)` | `x` if positive, arithmetic shift by `shift` otherwise |
| Sigmoid | `Sigmoid(inputScale, inputZeroPoint)` | Logistic activation `1 / (1 + e^-x)` |
| Tanh | `Tanh(inputScale, inputZeroPoint)` | Hyperbolic tangent |
| Softmax | `Softmax(lanes)` | Probability normalization |
| BatchNorm1D | `BatchNorm1D(...)` | 1D batch normalization (folded scale and shift) |
| LayerNorm1D | `LayerNorm1D(features, lanes)` | 1D layer normalization |
| MaxPool1D / 2D | `MaxPool1D(poolSize, stride)` / `MaxPool2D(poolSize, stride)` | Maximum pooling |
| AvgPool1D / 2D | `AvgPool1D(poolSize, stride)` / `AvgPool2D(poolSize, stride)` | Average pooling |

---

## 7. Quantization & Type Conversion

| Operation | Syntax | Description |
| :--- | :--- | :--- |
| Requantize | `Requantize(shift, targetType, ...)` / `requantize(...)` | Shift and saturate to a narrower integer type (e.g. `I32` to `I8`) |
| Cast | `Cast(targetType, ...)` / `cast(...)` | Convert between integer and floating-point (`FloatML`) types |
