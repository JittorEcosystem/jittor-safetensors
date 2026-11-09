# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Testing](testing.en.md) · [Support](support.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 3 selected nodes | Verified | [Execution result](#execution-0) | Declared scope is the three selected official nodes; remaining official tests and distributed nodes are out of scope |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

> Declared scope: the three selected official CPU nodes listed below; other devices are outside this selection.

<a id="roundtrip"></a>

## Tensor serialization and loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, [12], 120 bytes | Verified | [Execution result](#execution-2) | Declared scope is the float32 3x4 roundtrip on CPU/CUDA/Ascend; other dtypes, sizes and backends are out of scope |
| NVIDIA / CUDA | float32, [12], 120 bytes | Verified | [Execution result](#execution-3) | Declared scope is the float32 3x4 roundtrip on CPU/CUDA/Ascend; other dtypes, sizes and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | float32, [12], 120 bytes | Verified | [Execution result](#execution-4) | Declared scope is the float32 3x4 roundtrip on CPU/CUDA/Ascend; other dtypes, sizes and backends are out of scope |

<a id="partial-loading"></a>

## Lazy tensor-slice loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 2 tensors, slice [6, 2], 264 bytes | Verified | [Execution result](#execution-8) | Declared scope is the [:, :2] slice of a [6,4] tensor; other slices, dtypes and backends are out of scope |
| NVIDIA / CUDA | 2 tensors, slice [6, 2], 264 bytes | Verified | [Execution result](#execution-9) | Declared scope is the [:, :2] slice of a [6,4] tensor; other slices, dtypes and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | 2 tensors, slice [6, 2], 264 bytes | Verified | [Execution result](#execution-10) | Declared scope is the [:, :2] slice of a [6,4] tensor; other slices, dtypes and backends are out of scope |

<a id="shared-weights"></a>

## Shared-weight model save and restore

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | tied Linear, 2 saved keys, 272 bytes | Verified | [Execution result](#execution-14) | Declared scope is save_model/load_model on a tied Linear; other model structures and backends are out of scope |
| NVIDIA / CUDA | tied Linear, 2 saved keys, 272 bytes | Verified | [Execution result](#execution-15) | Declared scope is save_model/load_model on a tied Linear; other model structures and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | tied Linear, 2 saved keys, 272 bytes | Verified | [Execution result](#execution-16) | Declared scope is save_model/load_model on a tied Linear; other model structures and backends are out of scope |

<a id="metadata"></a>

## Remote weight metadata inspection

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 35552-byte header | Verified | [Execution result](#execution-20) | Declared scope is Range header parsing of the Qwen3-0.6B checkpoint; other checkpoints and metadata variants are out of scope |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="conversion"></a>

## Model weight format conversion

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, 3006562554→1503300296 bytes | Verified | [Execution result](#execution-22) | Declared scope is pickle-to-safetensors conversion of the Qwen3-0.6B checkpoint; other checkpoints and source formats are out of scope |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="loading-benchmark"></a>

## Model weight loading benchmark

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 311 tensors, 751632384 params, warmup 1, iterations 5 | Verified | [Execution result](#execution-24) | Declared scope is measured load_file versus torch.load on Qwen3-0.6B; no performance threshold is declared |
| NVIDIA / CUDA | 311 tensors, 751632384 params, warmup 1, iterations 5 | Verified | [Execution result](#execution-25) | Declared scope is measured load_file versus torch.load on Qwen3-0.6B; no performance threshold is declared |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | 311 tensors, 751632384 params, warmup 1, iterations 3 | Verified | [Execution result](#execution-26) | Declared scope is measured load_file versus torch.load on Qwen3-0.6B; no performance threshold is declared |

<a id="execution-results"></a>

## Execution summary

Host tooling: 54 passed.

<a id="execution-0"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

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

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.0009206 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-3"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA GeForce RTX 4090.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000818021 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-4"></a>

### Jittor / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: Ascend 910B3.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00244875 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-5"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00105439 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-6"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000958897 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-7"></a>

### Native PyTorch / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.10.0+cpu.

Device: Ascend 910B3.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00303126 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-8"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-9"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-10"></a>

### Jittor / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: Ascend 910B3.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-11"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-12"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-13"></a>

### Native PyTorch / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.10.0+cpu.

Device: Ascend 910B3.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-14"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-15"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA GeForce RTX 4090.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-16"></a>

### Jittor / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: Ascend 910B3.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-17"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-18"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-19"></a>

### Native PyTorch / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.10.0+cpu.

Device: Ascend 910B3.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-20"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-21"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 35552-byte header.

Result: exit 0; 2 range requests, 35560 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-22"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 311 tensors, 751632384 params, 3006562554→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-23"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, 1503363089→1503300296 bytes.

Result: exit 0; acbd73f9a4ad2c87…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-24"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 5.

Result: exit 0; safetensors 0.285514 s, pytorch 1.60117 s, 5.61×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-25"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 5.

Result: exit 0; safetensors 0.352186 s, pytorch 2.00243 s, 5.69×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-26"></a>

### Jittor / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`; jittor-compat `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5`.

Compat source: `0fa1e0a` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: Ascend 910B3.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 2.37613 s, pytorch 6.82121 s, 2.87×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-27"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 5.

Result: exit 0; safetensors 0.00590154 s, pytorch 0.194193 s, 32.91×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-28"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

Versions: Safetensors 0.8.0; Torch API 2.6.0+cu124.

Device: NVIDIA GeForce RTX 4090.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 5.

Result: exit 0; safetensors 0.31528 s, pytorch 0.350855 s, 1.11×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-29"></a>

### Native PyTorch / aarch64 / ASCEND

Versions: Safetensors 0.8.0; Torch API 2.10.0+cpu.

Device: Ascend 910B3.

Selected configuration: 311 tensors, 751632384 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.360898 s, pytorch 1.19215 s, 3.30×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.
