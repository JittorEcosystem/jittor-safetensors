# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Testing](testing.en.md) · [Support](support.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 3 selected nodes | Partially verified | [Execution result](#execution-0) | Remaining official tests, distributed/multi-process nodes; official nodes not selected on this device |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Not executed on this device |
| AMD / ROCm | No configuration recorded | Unverified | — | Not executed on this device |
| Ascend | No configuration recorded | Unverified | — | Not executed on this device |

<a id="roundtrip"></a>

## Tensor serialization and loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, [12], 120 bytes | Partially verified | [Execution result](#execution-2) | Other dtypes, sizes and backend configurations |
| NVIDIA / CUDA | float32, [12], 120 bytes | Partially verified | [Execution result](#execution-3) | Other dtypes, sizes and backend configurations |
| AMD / ROCm | No configuration recorded | Unverified | — | Not executed on this device |
| Ascend | No configuration recorded | Unverified | — | Not executed on this device |

<a id="partial-loading"></a>

## Lazy tensor-slice loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 2 tensors, slice [6, 2], 264 bytes | Partially verified | [Execution result](#execution-6) | Other slices, dtypes and backend configurations |
| NVIDIA / CUDA | 2 tensors, slice [6, 2], 264 bytes | Partially verified | [Execution result](#execution-7) | Other slices, dtypes and backend configurations |
| AMD / ROCm | No configuration recorded | Unverified | — | Not executed on this device |
| Ascend | No configuration recorded | Unverified | — | Not executed on this device |

<a id="shared-weights"></a>

## Shared-weight model save and restore

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | tied Linear, 2 saved keys, 272 bytes | Partially verified | [Execution result](#execution-10) | Depends on Jittor/jittor#18068 (unmerged); other model structures and backends |
| NVIDIA / CUDA | tied Linear, 2 saved keys, 272 bytes | Partially verified | [Execution result](#execution-11) | Depends on Jittor/jittor#18068 (unmerged); other model structures and backends |
| AMD / ROCm | No configuration recorded | Unverified | — | Not executed on this device |
| Ascend | No configuration recorded | Unverified | — | Not executed on this device |

> Requires the jittor-compat fix from [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

<a id="metadata"></a>

## Remote weight metadata inspection

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 35552-byte header | Partially verified | [Execution result](#execution-14) | Other checkpoints and metadata variants; non-CPU devices are not applicable (host-side parsing) |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="conversion"></a>

## Model weight format conversion

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, 3006562554→1503300296 bytes | Partially verified | [Execution result](#execution-16) | Other checkpoints and source formats; non-CPU devices are not applicable (host-side conversion) |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="loading-benchmark"></a>

## Model weight loading benchmark

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, warmup 1, iterations 3 | Partially verified | [Execution result](#execution-18) | Performance thresholds for other sizes and backends (measurements recorded, no target declared) |
| NVIDIA / CUDA | 311 tensors, 751632384 params, warmup 1, iterations 3 | Partially verified | [Execution result](#execution-19) | Performance thresholds for other sizes and backends (measurements recorded, no target declared) |
| AMD / ROCm | No configuration recorded | Unverified | — | Not executed on this device |
| Ascend | No configuration recorded | Unverified | — | Not executed on this device |

<a id="execution-results"></a>

## Execution summary

Host tooling: 53 passed.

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

### Jittor / AMD EPYC 7543 32-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000811522 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-4"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00121138 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-5"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00104572 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-6"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-7"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-8"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-9"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-10"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-11"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-12"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-13"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-14"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-15"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-16"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 751632384 params, 3006562554→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-17"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, 1503363089→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-18"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 1.26045 s, pytorch 1.74721 s, 1.39×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-19"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

Compat source: pending [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) (assumed to merge); pinned to `743419b` until then.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 1.17778 s, pytorch 1.37103 s, 1.16×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-20"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.0056674 s, pytorch 0.31218 s, 55.08×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-21"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.365827 s, pytorch 0.370302 s, 1.01×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.
