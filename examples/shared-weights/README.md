# 共享权重模型保存与恢复

按[快速开始](../../docs/quickstart.md)准备环境后运行：

```bash
python examples/shared-weights/run.py --output "$STATE/shared.safetensors"
```

按官方教程构造 `b = a` 的共享线性层，用 `save_model`/`load_model` 保存与恢复。文件只保留 `a.weight`/`a.bias`，元数据记录被省略的 `b.*` 别名；恢复后别名与共享存储重新建立，前向输出逐值一致。输出文件须不存在。
