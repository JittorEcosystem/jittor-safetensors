# Serialization benchmarks

[中文](benchmarks.md) · [English](benchmarks.en.md)

## In-memory round trip

Comparison mode A (released pin vs native default, eager): CPU float32 sequential tensor, saved and loaded in memory. Each iteration synchronizes and checks exact values, shape, dtype and device. Records include warmup, shape, versions, byte hash and all durations. Use independent candidate/reference environments and compilation caches with identical configurations.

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

The same checkpoint file, dtype and device are used on both backends. The file is the local Qwen3-0.6B model (`model.safetensors`, 311 tensors, 1,503,300,328 bytes, SHA-256 `f47f7117…96874b`). Jittor is 2.0.2 at `0fa1e0a563ff72d0f33cb9f3cc12c8e6a28c27d5` for both the core and jittor-compat, from the `2.0-refactor-zy` integration head; the native reference is PyTorch 2.11.0+cu126 with safetensors 0.8.0. Native TF32 is disabled, Jittor runs with `cuda_kernel_math='strict'`, both processes use 16 host threads, every iteration synchronizes, and warmup is excluded. Measured 2026-11-08 on an NVIDIA RTX 4090 (CUDA) and an AMD EPYC 7763 (CPU).

Comparison mode used on this page:

- **Mode A** - released-pin Jittor default vs native PyTorch default, eager, no candidate patch. The Jittor columns are the released framework at `0fa1e0a`. (Mode B, a candidate compat fix not in the released pin, has no rows on this page after the re-pin; the earlier candidate numbers became these Mode A results.)

Workloads: `load_full` is `load_file(model, device=...)`; `load_touch` loads and then reduces over every tensor so a zero-copy loader pays for reading the bytes; `save_bytes` is `save(...)` from a device-resident state dict; `save_file` writes that state dict through `save_file`; `slice_read` fetches 128 rows of 16 tensors through `safe_open().get_slice()`; `metadata` reads every tensor descriptor. `--warmup 2 --iterations 5`; the table reports the median, p90 and the untimed-before-warmup cold start are kept in the JSON. Sampled loaded tensors are compared byte-for-byte with the file, and the in-memory `save()` payload is decoded and compared with the source state dict.

Ratio = Jittor median / PyTorch median; greater than 1 means Jittor is slower. MB/s uses the 1.503 GB payload (or the fetched slice bytes).

### CPU

| Mode | Workload | Jittor | PyTorch | Ratio | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 0.284 s | 6.14 ms | 46.2× | 5294 | 244708 |
| A | `load_touch` | 0.287 s | 0.219 s | 1.31× | 5247 | 6862 |
| A | `save_bytes` | 1.403 s | 0.742 s | 1.89× | 1072 | 2026 |
| A | `save_file` | 3.060 s | 2.179 s | 1.40× | 491 | 690 |
| A | `slice_read` | 3.33 ms | 0.767 ms | 4.34× | 1260 | 5471 |
| A | `metadata` | 0.664 ms | 0.422 ms | 1.57× | — | — |

### CUDA (RTX 4090)

| Mode | Workload | Jittor | PyTorch | Ratio | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 0.352 s | 0.311 s | 1.13× | 4269 | 4834 |
| A | `load_touch` | 0.355 s | 0.315 s | 1.12× | 4240 | 4768 |
| A | `save_bytes` | 1.332 s | 0.955 s | 1.40× | 1129 | 1574 |
| A | `save_file` | 3.029 s | 2.563 s | 1.18× | 496 | 587 |
| A | `slice_read` | 3.98 ms | 2.37 ms | 1.68× | 1053 | 1768 |
| A | `metadata` | 0.772 ms | 0.477 ms | 1.62× | — | — |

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

### Framework update

`uyzhang/jittor` PR #21 (lazy SafeTensor range reads, direct BF16 transfer), PR #24 (`save_file` streams each tensor instead of joining a full payload copy) and PR #26 (`load_file` maps the checkpoint once) are merged into the pinned integration head `0fa1e0a`, so their effect is part of the Mode A table above rather than a candidate overlay. `uyzhang/jittor` PR #20 (CUDA collation placement) is merged in the same head but is not used by this checkpoint harness. The harness keeps `--candidate-overlay` for future candidate measurement; no candidate rows are presented as released evidence.

### Reading the numbers

- **Data is identical (Mode A).** The sampled loaded tensors match the file bytes, and `save()` produces the same payload SHA-256 (`738abe64…4fbc703`) on both backends, so the differences are speed, not values.
- **CPU `load_full` is a zero-copy comparison, not a copy comparison.** Native `load_file` on CPU returns tensors backed by the mmap and reads almost nothing (244 GB/s is page-fault-free mapping); Jittor materializes owned tensors. `load_touch` charges both backends for reading every byte and narrows the gap to 1.31×.
- **Partial loading is lazy in the pinned reader.** `get_slice()` reads only the requested byte range and metadata touches no payload bytes, so the pinned path is 1.6× (metadata) to 1.7× (slice) slower than the native Rust mmap reader on CUDA and 1.6×/4.3× on CPU. Before this pin the eager whole-tensor reader was 285×/105× slower on CUDA; that historical comparison is not part of the table.
- **Save keeps BF16 16-bit.** The pinned saver transfers BF16 as uint16 and produces the same payload bytes as native. Streaming writes narrow the remaining gap to 1.18–1.40× on CUDA and 1.40–1.89× on CPU; that remainder is conversion/transfer and, for `save_file`, disk I/O, not a dtype round-trip.
