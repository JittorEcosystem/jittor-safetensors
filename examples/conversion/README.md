# 模型权重格式转换

按[快速开始](../../docs/quickstart.md)准备环境，指定一个 safetensors 检查点：

```bash
python examples/conversion/run.py --model /path/to/model.safetensors --output "$STATE/weights.bin"
```

模拟官方 `convert.py` 的本地路径：把 pickle `.bin` 载入后经 `save_file` 转成 safetensors，再重新读取。对张量名、dtype、shape 与每个值做独立摘要，要求源文件、转换结果与再读结果完全一致。`.bin` 输出须不存在且位于仓库外。
