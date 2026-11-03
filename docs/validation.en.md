# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Testing](testing.en.md) · [Support](support.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 3 selected nodes | Partially verified | [Execution result](#execution-0) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="roundtrip"></a>

## Tensor serialization and loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, [12], 120 bytes | Partially verified | [Execution result](#execution-2) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="partial-loading"></a>

## Lazy tensor-slice loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 2 tensors, slice [6, 2], 264 bytes | Partially verified | [Execution result](#execution-4) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="shared-weights"></a>

## Shared-weight model save and restore

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | tied Linear, 2 saved keys, 272 bytes | Partially verified | [Execution result](#execution-6) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

> Requires the jittor-compat fix from [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

<a id="metadata"></a>

## Remote weight metadata inspection

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 35552-byte header | Partially verified | [Execution result](#execution-8) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="conversion"></a>

## Model weight format conversion

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, 3006562554→1503300296 bytes | Partially verified | [Execution result](#execution-10) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="loading-benchmark"></a>

## Model weight loading benchmark

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, warmup 1, iterations 3 | Partially verified | [Execution result](#execution-12) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution summary

Host tooling: 50 passed.

<a id="execution-0"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-1"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-2"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00085659 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-3"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00121138 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-4"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-5"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-6"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-7"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-8"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-9"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-10"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 751632384 params, 3006562554→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-11"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, 1503363089→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-12"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 1.26045 s, pytorch 1.74721 s, 1.39×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-13"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.0056674 s, pytorch 0.31218 s, 55.08×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.
