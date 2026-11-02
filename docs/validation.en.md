# Validation records

[Acceptance criteria](testing.en.md#acceptance)

<a id="unit-tests"></a>
## Unit tests

**Devices:** CPU; CUDA/ROCm/Ascend unverified.

**Host tooling:** 29 passed; source integrity, backend identity, phase outcomes and report generation.

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

**Versions:** Safetensors 0.8.0; Torch API 2.11.0+cpu.

**Selected configuration:** `tests/test_pt_comparison.py::TorchTestCase::test_serialization`, `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`, `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

**Result:** 3 passed; exit code 0.

**Evidence:** fixed upstream payload verified before/after execution; independent native Torch runtime.

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

**Versions:** Safetensors 0.8.0; Torch API 2.0.2.

**Sources:** Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

**Selected configuration:** `tests/test_pt_comparison.py::TorchTestCase::test_serialization`, `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`, `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

**Result:** 3 passed; exit code 0.

**Evidence:** fixed upstream payload verified before/after execution; zero Jittor fallback.

**Uncovered:** other models, dtypes, sizes and devices; distributed storage and production throughput. Serialization has no backward operation.

<a id="roundtrip"></a>
## Tensor serialization and loading

**Devices:** CPU; CUDA/ROCm/Ascend unverified.

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

**Versions:** Safetensors 0.8.0; Torch API 2.11.0+cpu.

**Selected configuration:** float32, [1048576], seed 0, warmup 2, iterations 10.

**Result:** exit 0; median 0.0404247 s; exact roundtrip.

**Evidence:** fixed upstream payload verified before/after execution; independent native Torch runtime.

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

**Versions:** Safetensors 0.8.0; Torch API 2.0.2.

**Sources:** Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

**Selected configuration:** float32, [1048576], seed 0, warmup 2, iterations 10.

**Result:** exit 0; median 0.0011022 s; exact roundtrip.

**Evidence:** fixed upstream payload verified before/after execution; zero Jittor fallback.

**Uncovered:** other models, dtypes, sizes and devices; distributed storage and production throughput. Serialization has no backward operation.
