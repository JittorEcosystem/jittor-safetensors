# 远程权重元数据读取

按[快速开始](../../docs/quickstart.md)准备环境，指定一个 safetensors 检查点：

```bash
python examples/metadata/run.py --model /path/to/model.safetensors
```

按官方教程只发送两个 HTTP Range 请求：先取 8 字节头部长度，再取 JSON 头部，解析张量名、dtype、shape 与参数总量；同时校验数据偏移都在文件内，并与本地文件头部逐字段比对。检查点不进入仓库。
