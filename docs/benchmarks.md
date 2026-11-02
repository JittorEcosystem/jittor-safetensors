# 序列化测速

CPU float32 顺序张量，执行内存保存和加载；每次同步并检查精确值、shape、dtype、设备。记录预热、规模、版本、字节哈希和全部耗时。原生与候选采用独立环境、独立编译缓存和同配置。

```bash
export JITTOR_HOME="$STATE/benchmark-cache"
export TMPDIR="$STATE/benchmark-tmp"
export XDG_CACHE_HOME="$STATE/benchmark-xdg"
mkdir -p "$JITTOR_HOME" "$TMPDIR" "$XDG_CACHE_HOME"
python tools/benchmark.py --backend jittor --elements 1048576 --warmup 2 --iterations 10 --evidence "$STATE/roundtrip.json"
# In an independent native environment:
python tools/benchmark.py --backend torch --elements 1048576 --warmup 2 --iterations 10 --evidence "$STATE/native-roundtrip.json"
```

当前工具没有峰值内存采样；L4 性能验收需要补足峰值内存及业务规模门槛。
