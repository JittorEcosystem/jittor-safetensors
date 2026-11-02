# 官方教程

使用固定版本的[入门示例](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx)、[Torch API](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/api/torch.mdx)和[共享权重说明](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx)。接入差异仅为启用 Jittor compat shim。

官方此快照没有独立 examples 目录；保存/加载任务使用官方 API，由本仓测速工具执行。发现目录收录原始测试节点与教程入口，测试数量不是支持率。

[可运行保存/加载示例](../examples/roundtrip/README.md)
