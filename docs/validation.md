# 验证记录

[中文](validation.md) · [English](validation.en.md)

按建议实施优先级排序，先从上面的任务开始。按任务和芯片查看代表配置与验证结果。

[Testing](testing.md) · [Support](support.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 3 个选定节点 | 验证 | [执行结果](#execution-0) | 声明范围为三个选定官方节点；其余官方测试与分布式节点不在本次范围 |
| NVIDIA / CUDA | 不适用 | 不适用 | — | 不适用 |
| AMD / ROCm | 不适用 | 不适用 | — | 不适用 |
| Ascend | 不适用 | 不适用 | — | 不适用 |

> 声明范围：下列三个选定的官方 CPU 节点；其他设备不在该选择内。

<a id="roundtrip"></a>

## 张量序列化与加载

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | float32, [12], 120 bytes | 验证 | [执行结果](#execution-2) | 声明范围为 float32 3×4 的 CPU/CUDA 往返；其他 dtype、规模与后端不在本次范围 |
| NVIDIA / CUDA | float32, [12], 120 bytes | 验证 | [执行结果](#execution-3) | 声明范围为 float32 3×4 的 CPU/CUDA 往返；其他 dtype、规模与后端不在本次范围 |
| AMD / ROCm | 未执行（无可用硬件） | 未验证 | — | 无可用 AMD ROCm 硬件；不影响其他设备 |
| Ascend | 未执行（无可用硬件） | 未验证 | — | 无可用 Ascend NPU 硬件；不影响其他设备 |

<a id="partial-loading"></a>

## 按需读取张量切片

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 2 个张量，切片 [6, 2]，264 字节 | 验证 | [执行结果](#execution-6) | 声明范围为 [6,4] 张量的 [:, :2] 切片；其他切片、dtype 与后端不在本次范围 |
| NVIDIA / CUDA | 2 个张量，切片 [6, 2]，264 字节 | 验证 | [执行结果](#execution-7) | 声明范围为 [6,4] 张量的 [:, :2] 切片；其他切片、dtype 与后端不在本次范围 |
| AMD / ROCm | 未执行（无可用硬件） | 未验证 | — | 无可用 AMD ROCm 硬件；不影响其他设备 |
| Ascend | 未执行（无可用硬件） | 未验证 | — | 无可用 Ascend NPU 硬件；不影响其他设备 |

<a id="shared-weights"></a>

## 共享权重模型保存与恢复

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 共享 Linear，保存 2 个键，272 字节 | 验证 | [执行结果](#execution-10) | 声明范围为共享 Linear 的 save_model/load_model；其他模型结构与后端不在本次范围 |
| NVIDIA / CUDA | 共享 Linear，保存 2 个键，272 字节 | 验证 | [执行结果](#execution-11) | 声明范围为共享 Linear 的 save_model/load_model；其他模型结构与后端不在本次范围 |
| AMD / ROCm | 未执行（无可用硬件） | 未验证 | — | 无可用 AMD ROCm 硬件；不影响其他设备 |
| Ascend | 未执行（无可用硬件） | 未验证 | — | 无可用 Ascend NPU 硬件；不影响其他设备 |

<a id="metadata"></a>

## 远程权重元数据读取

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，头部 35552 字节 | 验证 | [执行结果](#execution-14) | 声明范围为 Qwen3-0.6B 检查点的 Range 头部解析；其他检查点与元数据变体不在本次范围 |
| NVIDIA / CUDA | 不适用 | 不适用 | — | 不适用 |
| AMD / ROCm | 不适用 | 不适用 | — | 不适用 |
| Ascend | 不适用 | 不适用 | — | 不适用 |

<a id="conversion"></a>

## 模型权重格式转换

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，751632384 参数，3006562554→1503300296 字节 | 验证 | [执行结果](#execution-16) | 声明范围为 Qwen3-0.6B 的 pickle→safetensors 转换；其他检查点与源格式不在本次范围 |
| NVIDIA / CUDA | 不适用 | 不适用 | — | 不适用 |
| AMD / ROCm | 不适用 | 不适用 | — | 不适用 |
| Ascend | 不适用 | 不适用 | — | 不适用 |

<a id="loading-benchmark"></a>

## 模型权重加载测速

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，751632384 参数，预热 1，迭代 5 | 验证 | [执行结果](#execution-18) | 声明范围为 Qwen3-0.6B 的 load_file 对 torch.load 实测；未声明性能门槛 |
| NVIDIA / CUDA | 311 个张量，751632384 参数，预热 1，迭代 5 | 验证 | [执行结果](#execution-19) | 声明范围为 Qwen3-0.6B 的 load_file 对 torch.load 实测；未声明性能门槛 |
| AMD / ROCm | 未执行（无可用硬件） | 未验证 | — | 无可用 AMD ROCm 硬件；不影响其他设备 |
| Ascend | 未执行（无可用硬件） | 未验证 | — | 无可用 Ascend NPU 硬件；不影响其他设备 |

<a id="execution-results"></a>

## 执行摘要

维护工具检查：54 项通过。

<a id="execution-0"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定节点：

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

结果：3 项通过；退出码 0.

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-1"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定节点：

- `tests/test_pt_comparison.py::TorchTestCase::test_serialization`
- `tests/test_pt_comparison.py::TorchTestCase::test_in_memory`
- `tests/test_pt_comparison.py::TorchTestCase::test_zero_sized`

结果：3 项通过；退出码 0.

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-2"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00098722 s; 精确往返。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-3"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

设备：NVIDIA GeForce RTX 4090.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00107837 s; 精确往返。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-4"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00131415 s; 精确往返。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-5"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00106273 s; 精确往返。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-6"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：2 个张量，切片 [6, 2]，264 字节.

结果：exit 0; slice [6, 2] 与完整张量一致；精确。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-7"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

设备：NVIDIA GeForce RTX 4090.

选定配置：2 个张量，切片 [6, 2]，264 字节.

结果：exit 0; slice [6, 2] 与完整张量一致；精确。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-8"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：2 个张量，切片 [6, 2]，264 字节.

结果：exit 0; slice [6, 2] 与完整张量一致；精确。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-9"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：2 个张量，切片 [6, 2]，264 字节.

结果：exit 0; slice [6, 2] 与完整张量一致；精确。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-10"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-11"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

设备：NVIDIA GeForce RTX 4090.

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-12"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-13"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-14"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：311 个张量，头部 35552 字节.

结果：exit 0; 2 range requests, 35560 bytes fetched; 头部与本地文件一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-15"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：311 个张量，头部 35552 字节.

结果：exit 0; 2 range requests, 35560 bytes fetched; 头部与本地文件一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-16"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：311 个张量，751632384 参数，3006562554→1503300296 字节.

结果：exit 0; acbd73f9a4ad2c87…; 转换后的值精确一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-17"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：311 个张量，751632384 参数，1503363089→1503300296 字节.

结果：exit 0; acbd73f9a4ad2c87…; 转换后的值精确一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-18"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

选定配置：311 个张量，751632384 参数，预热 1，迭代 5.

结果：exit 0; safetensors 0.267685 s, pytorch 1.28528 s, 4.80×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-19"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0125d9506fd14996f33961d524c3d02aa3450752`; jittor-compat `0125d9506fd14996f33961d524c3d02aa3450752`.

compat 来源：`0125d95`，来自 `2.0-refactor-zy` 集成分支（[Jittor/jittor#18074](https://github.com/Jittor/jittor/pull/18074)）。

设备：NVIDIA GeForce RTX 4090.

选定配置：311 个张量，751632384 参数，预热 1，迭代 5.

结果：exit 0; safetensors 0.375683 s, pytorch 1.7469 s, 4.65×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-20"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：311 个张量，751632384 参数，预热 1，迭代 5.

结果：exit 0; safetensors 0.00612461 s, pytorch 0.18928 s, 30.90×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-21"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：311 个张量，751632384 参数，预热 1，迭代 5.

结果：exit 0; safetensors 0.325781 s, pytorch 0.359284 s, 1.10×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。
