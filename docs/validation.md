# 验证记录

[验收标准](testing.md#acceptance)

<a id="unit-tests"></a>
## 单测

**设备：** CPU；CUDA/ROCm/Ascend 未验证。

**维护工具单测：** 29 项通过；覆盖源码完整性、后端身份、阶段结果与报告生成。

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

**版本:** Safetensors 0.8.0; Torch API 2.11.0+cpu.

**已选配置：** `tests/test_pt_comparison.py::TorchTestCase::test_serialization`, `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`, `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

**结果：** 3 项通过；退出码 0.

**证据：** 执行前后校验固定上游完整文件；独立原生 Torch 环境。

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

**版本:** Safetensors 0.8.0; Torch API 2.0.2.

**源码：** Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

**已选配置：** `tests/test_pt_comparison.py::TorchTestCase::test_serialization`, `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`, `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

**结果：** 3 项通过；退出码 0.

**证据：** 执行前后校验固定上游完整文件；Jittor fallback 无增加。

**未覆盖：** 其他模型、dtype、规模与设备；分布式存储及生产吞吐。序列化不涉及反向传播。

<a id="roundtrip"></a>
## 张量序列化与加载

**设备：** CPU；CUDA/ROCm/Ascend 未验证。

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

**版本:** Safetensors 0.8.0; Torch API 2.11.0+cpu.

**已选配置：** float32, [1048576], seed 0, warmup 2, iterations 10.

**结果：** exit 0; median 0.0404247 s; exact roundtrip.

**证据：** 执行前后校验固定上游完整文件；独立原生 Torch 环境。

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

**版本:** Safetensors 0.8.0; Torch API 2.0.2.

**源码：** Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

**已选配置：** float32, [1048576], seed 0, warmup 2, iterations 10.

**结果：** exit 0; median 0.0011022 s; exact roundtrip.

**证据：** 执行前后校验固定上游完整文件；Jittor fallback 无增加。

**未覆盖：** 其他模型、dtype、规模与设备；分布式存储及生产吞吐。序列化不涉及反向传播。
