# Validation records

[中文](validation.md) · [English](validation.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Representative configurations and results by task and device.

[Testing](testing.en.md) · [Support](support.en.md)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 3 selected nodes | Partially verified | [Execution result](#execution-1) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="roundtrip"></a>

## Tensor serialization and loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, [1048576], 4194384 bytes | Partially verified | [Execution result](#execution-3) | Other configurations |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="partial-loading"></a>

## Lazy tensor-slice loading

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="shared-weights"></a>

## Shared-weight model save and restore

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="metadata"></a>

## Remote weight metadata inspection

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="conversion"></a>

## Model weight format conversion

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="loading-benchmark"></a>

## Model weight loading benchmark

[Official example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution summary

Host tooling: 31 passed.

<a id="execution-0"></a>

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-1"></a>

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

Selected nodes:

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

Result: 3 passed; exit code 0.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.

<a id="execution-2"></a>

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.11.0+cpu.

Selected configuration: float32, [1048576], seed 0, warmup 2, iterations 10.

Result: exit 0; median 0.0404247 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; independent native Torch runtime.

<a id="execution-3"></a>

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

Versions: Safetensors 0.8.0; Torch API 2.0.2.

Sources: Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

Selected configuration: float32, [1048576], seed 0, warmup 2, iterations 10.

Result: exit 0; median 0.0011022 s; exact roundtrip.

Evidence: fixed upstream payload checked before and after execution; zero Jittor fallback.
