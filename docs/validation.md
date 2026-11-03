# 验证记录

[中文](validation.md) · [English](validation.en.md)

按建议实施优先级排序，先从上面的任务开始。按任务和芯片查看代表配置与验证结果。

[Testing](testing.md) · [Support](support.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 3 个选定节点 | 部分验证 | [执行结果](#execution-1) | 其他配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="roundtrip"></a>

## 张量序列化与加载

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | float32, [1048576], 4194384 bytes | 部分验证 | [执行结果](#execution-3) | 其他配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="partial-loading"></a>

## 按需读取张量切片

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="shared-weights"></a>

## 共享权重模型保存与恢复

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="metadata"></a>

## 远程权重元数据读取

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="conversion"></a>

## 模型权重格式转换

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="loading-benchmark"></a>

## 模型权重加载测速

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="execution-results"></a>

## 执行摘要

维护工具检查：31 项通过。

<a id="execution-0"></a>

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定节点：

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

结果：3 项通过；退出码 0.

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-1"></a>

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

选定节点：

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

结果：3 项通过；退出码 0.

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-2"></a>

### Native PyTorch / AMD EPYC 9554 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：float32, [1048576], seed 0, warmup 2, iterations 10.

结果：exit 0; median 0.0404247 s; exact roundtrip.

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-3"></a>

### Jittor / AMD EPYC 9554 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `f175b127ef388f13f5f9c28c4acfbcd93cdcfdd0`.

选定配置：float32, [1048576], seed 0, warmup 2, iterations 10.

结果：exit 0; median 0.0011022 s; exact roundtrip.

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。
