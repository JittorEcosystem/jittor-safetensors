# Serialization benchmarks

CPU float32 sequential tensor, saved and loaded in memory. Each iteration synchronizes and checks exact values, shape, dtype and device. Records include warmup, shape, versions, byte hash and all durations. Use independent candidate/reference environments and compilation caches with identical configurations.

```bash
export JITTOR_HOME="$STATE/benchmark-cache"
export TMPDIR="$STATE/benchmark-tmp"
export XDG_CACHE_HOME="$STATE/benchmark-xdg"
mkdir -p "$JITTOR_HOME" "$TMPDIR" "$XDG_CACHE_HOME"
python tools/benchmark.py --backend jittor --elements 1048576 --warmup 2 --iterations 10 --evidence "$STATE/roundtrip.json"
# In an independent native environment:
python tools/benchmark.py --backend torch --elements 1048576 --warmup 2 --iterations 10 --evidence "$STATE/native-roundtrip.json"
```

Peak memory is not sampled by this tool; L4 performance acceptance also requires peak memory and workload-size thresholds.
