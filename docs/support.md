# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

按建议实施优先级排序，先从上面的任务开始。点击芯片状态查看已测配置与结果。

[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance)

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | [部分验证](validation.md#unit-tests)<br>3 个选定节点 | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [张量序列化与加载](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx) | [部分验证](validation.md#roundtrip)<br>1 个选定配置 | [未验证](validation.md#roundtrip) | [未验证](validation.md#roundtrip) | [未验证](validation.md#roundtrip) |
