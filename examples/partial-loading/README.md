# 按需读取张量切片

按[快速开始](../../docs/quickstart.md)准备环境后运行：

```bash
python examples/partial-loading/run.py --output "$STATE/partial.safetensors"
```

演示官方 `safe_open` 的 `get_slice`：只读取 `embedding` 的 `[:, :2]` 切片和 `attention` 整张量，逐值核对切片与完整张量，并记录文件哈希。输出文件须不存在。
