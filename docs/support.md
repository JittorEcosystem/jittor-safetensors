# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

按建议实施优先级排序，先从上面的任务开始。点击芯片状态查看已测配置与结果。

[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance)

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | [验证](validation.md#unit-tests)<br>3 个选定节点 | [不适用](validation.md#unit-tests) | [不适用](validation.md#unit-tests) | [不适用](validation.md#unit-tests) |
| [张量序列化与加载](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage) | [验证](validation.md#roundtrip)<br>1 个选定配置 | [验证](validation.md#roundtrip)<br>1 个选定配置 | [未验证](validation.md#roundtrip) | [验证](validation.md#roundtrip)<br>1 个选定配置 |
| [按需读取张量切片](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors) | [验证](validation.md#partial-loading)<br>1 个选定配置 | [验证](validation.md#partial-loading)<br>1 个选定配置 | [未验证](validation.md#partial-loading) | [验证](validation.md#partial-loading)<br>1 个选定配置 |
| [共享权重模型保存与恢复](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx) | [验证](validation.md#shared-weights)<br>1 个选定配置 | [验证](validation.md#shared-weights)<br>1 个选定配置 | [未验证](validation.md#shared-weights) | [验证](validation.md#shared-weights)<br>1 个选定配置 |
| [远程权重元数据读取](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx) | [验证](validation.md#metadata)<br>1 个选定配置 | [不适用](validation.md#metadata) | [不适用](validation.md#metadata) | [不适用](validation.md#metadata) |
| [模型权重格式转换](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md) | [验证](validation.md#conversion)<br>1 个选定配置 | [不适用](validation.md#conversion) | [不适用](validation.md#conversion) | [不适用](validation.md#conversion) |
| [模型权重加载测速](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx) | [验证](validation.md#loading-benchmark)<br>1 个选定配置 | [验证](validation.md#loading-benchmark)<br>1 个选定配置 | [未验证](validation.md#loading-benchmark) | [验证](validation.md#loading-benchmark)<br>1 个选定配置 |
