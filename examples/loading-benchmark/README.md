# 模型权重加载测速

按[快速开始](../../docs/quickstart.md)准备环境，指定一个 safetensors 检查点：

```bash
python examples/loading-benchmark/run.py --model /path/to/model.safetensors \
    --workdir "$STATE/bench" --warmup 1 --iterations 5
```

按官方测速教程比较 `safetensors.torch.load_file` 与 `torch.load` 加载同一检查点的时间。先写出 pickle `.bin`，校验两种格式的每个值一致，再分别预热并记录全部耗时中位数、设备放置与峰值内存。CUDA 运行时设置 `--device cuda`；输出 `SAFETENSORS_FAST_GPU` 由脚本置位。
