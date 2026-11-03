# 验证记录

[中文](validation.md) · [English](validation.en.md)

按建议实施优先级排序，先从上面的任务开始。按任务和芯片查看代表配置与验证结果。

[Testing](testing.md) · [Support](support.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 3 个选定节点 | 部分验证 | [执行结果](#execution-0) | 其余官方测试、分布式/多进程节点；未选该设备的官方节点 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| Ascend | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |

<a id="roundtrip"></a>

## 张量序列化与加载

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | float32, [12], 120 bytes | 部分验证 | [执行结果](#execution-2) | 其他 dtype、规模与后端配置 |
| NVIDIA / CUDA | float32, [12], 120 bytes | 部分验证 | [执行结果](#execution-3) | 其他 dtype、规模与后端配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| Ascend | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |

<a id="partial-loading"></a>

## 按需读取张量切片

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 2 个张量，切片 [6, 2]，264 字节 | 部分验证 | [执行结果](#execution-6) | 其他切片、dtype 与后端配置 |
| NVIDIA / CUDA | 2 个张量，切片 [6, 2]，264 字节 | 部分验证 | [执行结果](#execution-7) | 其他切片、dtype 与后端配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| Ascend | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |

<a id="shared-weights"></a>

## 共享权重模型保存与恢复

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 共享 Linear，保存 2 个键，272 字节 | 部分验证 | [执行结果](#execution-10) | 依赖 Jittor/jittor#18068（未合并）；其他模型结构与后端 |
| NVIDIA / CUDA | 共享 Linear，保存 2 个键，272 字节 | 部分验证 | [执行结果](#execution-11) | 依赖 Jittor/jittor#18068（未合并）；其他模型结构与后端 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| Ascend | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |

> 依赖 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068) 的 jittor-compat 修复（假定合并）；在此之前固定到 `743419b`。

<a id="metadata"></a>

## 远程权重元数据读取

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，头部 35552 字节 | 部分验证 | [执行结果](#execution-14) | 其他检查点与元数据变体；非 CPU 设备不适用（主机侧解析） |
| NVIDIA / CUDA | 不适用 | 不适用 | — | 不适用 |
| AMD / ROCm | 不适用 | 不适用 | — | 不适用 |
| Ascend | 不适用 | 不适用 | — | 不适用 |

<a id="conversion"></a>

## 模型权重格式转换

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，751632384 参数，3006562554→1503300296 字节 | 部分验证 | [执行结果](#execution-16) | 其他检查点与源格式；非 CPU 设备不适用（主机侧转换） |
| NVIDIA / CUDA | 不适用 | 不适用 | — | 不适用 |
| AMD / ROCm | 不适用 | 不适用 | — | 不适用 |
| Ascend | 不适用 | 不适用 | — | 不适用 |

<a id="loading-benchmark"></a>

## 模型权重加载测速

[官方示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 311 个张量，751632384 参数，预热 1，迭代 3 | 部分验证 | [执行结果](#execution-18) | 其他规模与后端的性能门槛（仅记录实测，未声明目标） |
| NVIDIA / CUDA | 311 个张量，751632384 参数，预热 1，迭代 3 | 部分验证 | [执行结果](#execution-19) | 其他规模与后端的性能门槛（仅记录实测，未声明目标） |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |
| Ascend | 尚未登记配置 | 未验证 | — | 尚未在该设备执行 |

<a id="execution-results"></a>

## 执行摘要

维护工具检查：53 项通过。

<a id="execution-0"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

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

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00085659 s; 精确往返。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-3"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

设备：NVIDIA GeForce RTX 4090.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.000811522 s; 精确往返。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-4"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00121138 s; 精确往返。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-5"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：float32, [12], 120 bytes.

结果：exit 0; median 0.00104572 s; 精确往返。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-6"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

选定配置：2 个张量，切片 [6, 2]，264 字节.

结果：exit 0; slice [6, 2] 与完整张量一致；精确。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-7"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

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

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-11"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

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

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：共享 Linear，保存 2 个键，272 字节.

结果：exit 0; saved ['a.bias', 'a.weight']; alias 恢复且前向输出一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-14"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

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

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

选定配置：311 个张量，751632384 参数，3006562554→1503300296 字节.

结果：exit 0; acbd73f9a4ad2c87…; 转换后的值精确一致。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-17"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：311 个张量，751632384 参数，1503363089→1503300296 字节.

结果：exit 0; acbd73f9a4ad2c87…; 转换后的值精确一致。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-18"></a>

### Jittor / AMD EPYC 7543 32-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

选定配置：311 个张量，751632384 参数，预热 1，迭代 3.

结果：exit 0; safetensors 1.26045 s, pytorch 1.74721 s, 1.39×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-19"></a>

### Jittor / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.0.2.

源码：Jittor `0a23c2410cf3571e15200466b4caf4019f90d8cf`; jittor-compat `743419bd64027b9b1c3873194327d5749f6e0347`.

compat 来源：待合并的 [Jittor/jittor#18068](https://github.com/Jittor/jittor/pull/18068)（假定合并）；在此之前固定为 `743419b`。

设备：NVIDIA GeForce RTX 4090.

选定配置：311 个张量，751632384 参数，预热 1，迭代 3.

结果：exit 0; safetensors 1.17778 s, pytorch 1.37103 s, 1.16×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；Jittor fallback 无增加。

<a id="execution-20"></a>

### Native PyTorch / AMD EPYC 7543 32-Core Processor / CPU

版本：Safetensors 0.8.0; Torch API 2.11.0+cpu.

选定配置：311 个张量，751632384 参数，预热 1，迭代 3.

结果：exit 0; safetensors 0.0056674 s, pytorch 0.31218 s, 55.08×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。

<a id="execution-21"></a>

### Native PyTorch / AMD EPYC 7763 64-Core Processor / CUDA

版本：Safetensors 0.8.0; Torch API 2.6.0+cu124.

设备：NVIDIA GeForce RTX 4090.

选定配置：311 个张量，751632384 参数，预热 1，迭代 3.

结果：exit 0; safetensors 0.365827 s, pytorch 0.370302 s, 1.01×; 设备放置已验证。

证据：执行前后校验固定上游完整文件；独立原生 Torch 环境。
