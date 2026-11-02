# 张量保存与加载

按[快速开始](../../docs/quickstart.md)准备环境后运行：

```bash
python examples/roundtrip/run.py --output "$STATE/example.safetensors"
```

原生 PyTorch 与 Jittor compat 使用同一官方 API。示例使用 CPU float32、3×4 权重，保存并精确验证重载值；输出文件须不存在。
