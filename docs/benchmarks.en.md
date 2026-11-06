# Serialization benchmarks

[中文](benchmarks.md) · [English](benchmarks.en.md)

## In-memory round trip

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

Peak memory is not sampled by the round-trip tool; L4 performance acceptance also requires peak memory and workload-size thresholds.

## Real checkpoint: Jittor versus native PyTorch

The same checkpoint file, dtype and device are used on both backends. The file is the local Qwen3-0.6B model (`model.safetensors`, 311 tensors, 1,503,300,328 bytes, SHA-256 `f47f7117…96874b`). Jittor is 2.0.2 at `0a23c241` with jittor-compat `b7b64aa9`; the native reference is PyTorch 2.11.0+cu126 with safetensors 0.8.0. Native TF32 is disabled, Jittor runs with `cuda_kernel_math='strict'`, both processes use 16 host threads, every iteration synchronizes, and warmup is excluded. Measured 2026-11-06 on an NVIDIA RTX 4090 (CUDA) and an AMD EPYC 7763 (CPU).

Workloads: `load_full` is `load_file(model, device=...)`; `load_touch` loads and then reduces over every tensor so a zero-copy loader pays for reading the bytes; `save_bytes` is `save(...)` from a device-resident state dict; `save_file` writes that state dict through `save_file`; `slice_read` fetches 128 rows of 16 tensors through `safe_open().get_slice()`; `metadata` reads every tensor descriptor. `--warmup 2 --iterations 5`; the table reports the median, p90 and the untimed-before-warmup cold start are kept in the JSON. Sampled loaded tensors are compared byte-for-byte with the file, and the in-memory `save()` payload is decoded and compared with the source state dict.

Ratio = Jittor median / PyTorch median; greater than 1 means Jittor is slower. MB/s uses the 1.503 GB payload (or the fetched slice bytes).

### CPU

| Workload | Jittor | PyTorch | Ratio | Jittor MB/s | PyTorch MB/s |
|---|---:|---:|---:|---:|---:|
| `load_full` | 1.114 s | 6.86 ms | 162× | 1350 | 219044 |
| `load_touch` | 1.123 s | 0.135 s | 8.30× | 1338 | 11104 |
| `save_bytes` | 3.180 s | 0.513 s | 6.20× | 473 | 2931 |
| `save_file` | 5.941 s | 2.798 s | 2.12× | 253 | 537 |
| `slice_read` | 0.402 s | 0.876 ms | 459× | 10.4 | 4791 |
| `metadata` | 0.195 s | 0.501 ms | 389× | — | — |

### CUDA (RTX 4090)

| Workload | Jittor | PyTorch | Ratio | Jittor MB/s | PyTorch MB/s |
|---|---:|---:|---:|---:|---:|
| `load_full` | 1.545 s | 0.336 s | 4.59× | 973 | 4469 |
| `load_touch` | 1.526 s | 0.338 s | 4.52× | 985 | 4450 |
| `save_bytes` | 2.815 s | 0.953 s | 2.95× | 534 | 1578 |
| `save_file` | 5.341 s | 2.748 s | 1.94× | 281 | 547 |
| `slice_read` | 0.269 s | 2.55 ms | 105× | 15.6 | 1644 |
| `metadata` | 0.158 s | 0.555 ms | 285× | — | — |

Reproduce (run each backend in its own environment; native must not inherit `JITTOR_TORCH_SHIM`):

```bash
python tools/benchmark_checkpoint.py --backend jittor --device cuda \
  --model /path/to/model.safetensors --scratch-dir "$STATE/scratch" \
  --workloads load_full,load_touch,save_bytes,save_file,slice_read,metadata \
  --warmup 2 --iterations 5 --evidence "$STATE/jittor-cuda.json"
python tools/benchmark_checkpoint.py --backend torch --device cuda \
  --model /path/to/model.safetensors --scratch-dir "$STATE/scratch" \
  --workloads load_full,load_touch,save_bytes,save_file,slice_read,metadata \
  --warmup 2 --iterations 5 --evidence "$STATE/native-cuda.json"
python tools/compare_benchmarks.py "$STATE/jittor-cuda.json" "$STATE/native-cuda.json"
```

### Reading the numbers

- **Data is identical.** The sampled loaded tensors match the file bytes, and `save()` produces the same payload SHA-256 (`738abe64…4fbc703`) on both backends, so the differences are speed, not values.
- **CPU `load_full` is a zero-copy comparison, not a copy comparison.** Native `load_file` on CPU returns tensors backed by the mmap and reads almost nothing (219 GB/s is page-fault-free mapping); Jittor materializes owned tensors. `load_touch` charges both backends for reading every byte and narrows the gap to 8.3×.
- **Partial loading is an implementation gap in the pinned compatibility layer.** Under the shim, `safetensors` is served by jittor-compat's pure-Python reader. Its `get_slice()` calls `_entry()`, which opens the file and reads the *entire* tensor on every access, while the native Rust reader is lazy and metadata-only. That is why `metadata` and `slice_read` grow with tensor size (311 descriptors, including a 311 MB tensor) rather than tracking arithmetic throughput.
- **Save is slower because bf16 crosses float32.** The compat saver snapshots bf16 values as float32 and re-encodes the upper 16 bits; native copies bf16 bytes directly. The extra host conversion explains the 2–6× save gap.
- A semantics-preserving compatibility optimization (lazy slice reads, direct bf16 transfer) is the measured direction for closing the partial-loading gap; it is a Jittor/jittor-compat change, not an adapter change, and is tracked separately from this pinned-framework table.
