# 序列化测速

[中文](benchmarks.md) · [English](benchmarks.en.md)

## 内存往返

比较模式 A（固定版本 vs 原生默认，eager）：CPU float32 顺序张量，执行内存保存和加载；每次同步并检查精确值、shape、dtype、设备。记录预热、规模、版本、字节哈希和全部耗时。原生与候选采用独立环境、独立编译缓存和同配置。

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

## 真实检查点：Jittor 与原生 PyTorch

两个后端使用同一检查点文件、dtype 与设备。文件为本地 Qwen3-0.6B 模型（`model.safetensors`，311 个张量，1,503,300,328 字节，SHA-256 `f47f7117…96874b`）。Jittor 为 2.0.2，核心与 jittor-compat 均固定为 `0125d9506fd14996f33961d524c3d02aa3450752`（来自 `2.0-refactor-zy` 集成分支头）；原生参考为 PyTorch 2.11.0+cu126 与 safetensors 0.8.0。原生关闭 TF32，Jittor 使用 `cuda_kernel_math='strict'`，两个进程均使用 16 个主机线程，每轮同步并排除预热。测量日期 2026-11-06，设备为 NVIDIA RTX 4090（CUDA）与 AMD EPYC 7763（CPU）。

本页使用的比较模式：

- **模式 A** —— 固定版本 Jittor 默认配置 vs 原生 PyTorch 默认配置（eager），不含候选补丁。Jittor 列即固定于 `0125d95` 的已发布框架。（模式 B 是未进入固定版本的候选兼容修复；本次重新固定后本页已无模式 B 行，原候选数字已成为这些模式 A 结果。）

工作负载：`load_full` 为 `load_file(model, device=...)`；`load_touch` 在加载后对每个张量做归约，使零拷贝加载器也为实际读取字节计时；`save_bytes` 从设备常驻 state dict 调用 `save(...)`；`save_file` 用 `save_file` 写出同一 state dict；`slice_read` 通过 `safe_open().get_slice()` 读取 16 个张量各 128 行；`metadata` 读取全部张量描述符。`--warmup 2 --iterations 5`；表中为中位数，p90 与预热前冷启动单独保留在 JSON 中。抽样张量与文件逐字节比对，内存 `save()` 载荷解码后与源 state dict 比对。

比值 = Jittor 中位数 / PyTorch 中位数；大于 1 表示 Jittor 更慢。MB/s 按 1.503 GB 载荷（或实际读取的切片字节）计算。

### CPU

| 模式 | 工作负载 | Jittor | PyTorch | 比值 | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 0.490 s | 7.03 ms | 69.7× | 3069 | 213900 |
| A | `load_touch` | 0.512 s | 0.151 s | 3.39× | 2934 | 9948 |
| A | `save_bytes` | 3.393 s | 0.805 s | 4.22× | 443 | 1868 |
| A | `save_file` | 5.630 s | 2.280 s | 2.47× | 267 | 659 |
| A | `slice_read` | 4.18 ms | 0.895 ms | 4.67× | 1004 | 4687 |
| A | `metadata` | 0.754 ms | 0.517 ms | 1.46× | — | — |

### CUDA（RTX 4090）

| 模式 | 工作负载 | Jittor | PyTorch | 比值 | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 0.473 s | 0.371 s | 1.28× | 3178 | 4054 |
| A | `load_touch` | 0.473 s | 0.374 s | 1.26× | 3176 | 4015 |
| A | `save_bytes` | 1.915 s | 1.040 s | 1.84× | 785 | 1446 |
| A | `save_file` | 4.863 s | 2.414 s | 2.01× | 309 | 623 |
| A | `slice_read` | 4.34 ms | 2.59 ms | 1.68× | 966 | 1620 |
| A | `metadata` | 0.740 ms | 0.542 ms | 1.37× | — | — |

复现（每个后端在独立环境中运行；原生环境不得继承 `JITTOR_TORCH_SHIM`）：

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

### 框架更新

`uyzhang/jittor` PR #21（SafeTensor 惰性区间读取、bf16 直接传输）已合并到固定集成头 `0125d95`，因此其效果属于上表的模式 A，而不是候选覆盖层。`uyzhang/jittor` PR #20（CUDA 拼批放置）也在同一头中，但本检查点测速工具不使用该路径。工具保留 `--candidate-overlay` 供未来候选测量，本页不把候选行作为已发布证据。

### 结果解读

- **数据完全一致（模式 A）。** 抽样加载张量与文件字节一致，`save()` 在两个后端产生相同载荷 SHA-256（`738abe64…4fbc703`），差异只在速度而不在数值。
- **CPU `load_full` 是零拷贝差异，不是拷贝速度差异。** 原生 CPU `load_file` 返回 mmap 支撑的张量，几乎不读取数据（214 GB/s 来自按需映射）；Jittor 必须物化自有张量。`load_touch` 让两个后端都实际读完所有字节，差距收窄到 3.4×。
- **固定版本的读取器已改为惰性。** `get_slice()` 只读取请求的字节区间，元数据不读取载荷，因此固定路径在 CUDA 上比原生 Rust mmap 读取器慢 1.4×（metadata）到 1.7×（slice），CPU 上为 1.5×/4.7×。重新固定之前，急切读取整个张量的实现曾在 CUDA 上慢 285×/105×；该历史比较不属于本表。
- **保存保持 bf16 16 位。** 固定版本的保存器把 bf16 作为 uint16 传输，并产生与原生相同的载荷字节。剩余 1.8–2.0×（CUDA）与 2.5–4.2×（CPU）的差距来自转换/传输，`save_file` 还包括磁盘 I/O，而不是 dtype 往返。
