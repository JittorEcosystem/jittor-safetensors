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
| CPU | float32, [12], 120 bytes | Verified | [Execution result](#execution-2) | Declared scope is the float32 3x4 roundtrip on CPU/CUDA; other dtypes, sizes and backends are out of scope |
| NVIDIA / CUDA | float32, [12], 120 bytes | Verified | [Execution result](#execution-3) | Declared scope is the float32 3x4 roundtrip on CPU/CUDA; other dtypes, sizes and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | Not executed (hardware absent) | Unverified | — | No Ascend NPU hardware available; non-blocking for other devices |

<a id="partial-loading"></a>

## Lazy tensor-slice loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 2 tensors, slice [6, 2], 264 bytes | Verified | [Execution result](#execution-6) | Declared scope is the [:, :2] slice of a [6,4] tensor; other slices, dtypes and backends are out of scope |
| NVIDIA / CUDA | 2 tensors, slice [6, 2], 264 bytes | Verified | [Execution result](#execution-7) | Declared scope is the [:, :2] slice of a [6,4] tensor; other slices, dtypes and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | Not executed (hardware absent) | Unverified | — | No Ascend NPU hardware available; non-blocking for other devices |

<a id="shared-weights"></a>

## Shared-weight model save and restore

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | tied Linear, 2 saved keys, 272 bytes | Verified | [Execution result](#execution-10) | Declared scope is save_model/load_model on a tied Linear; other model structures and backends are out of scope |
| NVIDIA / CUDA | tied Linear, 2 saved keys, 272 bytes | Verified | [Execution result](#execution-11) | Declared scope is save_model/load_model on a tied Linear; other model structures and backends are out of scope |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | Not executed (hardware absent) | Unverified | — | No Ascend NPU hardware available; non-blocking for other devices |

<a id="metadata"></a>

## Remote weight metadata inspection

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 206 tensors, 24048-byte header | Verified | [Execution result](#execution-14) | Declared scope is Range header parsing of the BERT base uncased checkpoint; other checkpoints and metadata variants are out of scope |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="conversion"></a>

## Model weight format conversion

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 206 tensors, 110106428 params, 440448477→440449744 bytes | Verified | [Execution result](#execution-16) | Declared scope is pickle-to-safetensors conversion of the BERT base uncased checkpoint; other checkpoints and source formats are out of scope |
| NVIDIA / CUDA | Not applicable | Not applicable | — | Not applicable |
| AMD / ROCm | Not applicable | Not applicable | — | Not applicable |
| Ascend | Not applicable | Not applicable | — | Not applicable |

<a id="loading-benchmark"></a>

## Model weight loading benchmark

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 206 tensors, 110106428 params, warmup 1, iterations 3 | Verified | [Execution result](#execution-18) | Declared scope is measured load_file versus torch.load on BERT base uncased; no performance threshold is declared |
| NVIDIA / CUDA | 206 tensors, 110106428 params, warmup 1, iterations 3 | Verified | [Execution result](#execution-19) | Declared scope is measured load_file versus torch.load on BERT base uncased; no performance threshold is declared |
| AMD / ROCm | Not executed (hardware absent) | Unverified | — | No AMD ROCm hardware available; non-blocking for other devices |
| Ascend | Not executed (hardware absent) | Unverified | — | No Ascend NPU hardware available; non-blocking for other devices |

<a id="execution-results"></a>

## Execution summary

Host tooling: 54 passed.

<a id="execution-0"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-1"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-2"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000464132 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-3"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA A800 80GB PCIe.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000652091 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-4"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.000306833 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-5"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Device: NVIDIA A800 80GB PCIe.

Selected configuration: float32, [12], 120 bytes.

Result: exit 0; median 0.00239697 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-6"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-7"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA A800 80GB PCIe.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-8"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-9"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Device: NVIDIA A800 80GB PCIe.

Selected configuration: 2 tensors, slice [6, 2], 264 bytes.

Result: exit 0; slice [6, 2] matches the full tensor; exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-10"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-11"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA A800 80GB PCIe.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-12"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-13"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Device: NVIDIA A800 80GB PCIe.

Selected configuration: tied Linear, 2 saved keys, 272 bytes.

Result: exit 0; saved ['a.bias', 'a.weight']; alias restored and forward outputs equal.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-14"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 206 tensors, 24048-byte header.

Result: exit 0; 2 range requests, 24056 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-15"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: 206 tensors, 24048-byte header.

Result: exit 0; 2 range requests, 24056 bytes fetched; header matches the local file.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-16"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 206 tensors, 110106428 params, 440448477→440449744 bytes.

Result: exit 0; 80019bb8b4cf45bc…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-17"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: 206 tensors, 110106428 params, 440491811→440449744 bytes.

Result: exit 0; 80019bb8b4cf45bc…; converted values exact.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-18"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Selected configuration: 206 tensors, 110106428 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.0936086 s, pytorch 0.299536 s, 3.20×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-19"></a>

### Jittor / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `e9f936937565ecf5608eabaa86b82f91385fcd60`; jittor-compat `e9f936937565ecf5608eabaa86b82f91385fcd60`.

Compat source: `e9f9369` from the `2.0-refactor-zy` integration branch ([Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)).

Device: NVIDIA A800 80GB PCIe.

Selected configuration: 206 tensors, 110106428 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.290179 s, pytorch 0.603397 s, 2.08×; placement verified.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-20"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Selected configuration: 206 tensors, 110106428 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.00415781 s, pytorch 0.133478 s, 32.10×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-21"></a>

### Native PyTorch / Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz / CUDA

Versions: Safetensors 0.8.0; Torch API 2.11.0+cu126.

Device: NVIDIA A800 80GB PCIe.

Selected configuration: 206 tensors, 110106428 params, warmup 1, iterations 3.

Result: exit 0; safetensors 0.109389 s, pytorch 0.21843 s, 2.00×; placement verified.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.
