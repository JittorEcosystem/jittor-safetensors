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

两个后端使用同一检查点文件、dtype 与设备。文件为本地 Qwen3-0.6B 模型（`model.safetensors`，311 个张量，1,503,300,328 字节，SHA-256 `f47f7117…96874b`）。Jittor 为 2.0.2（`0a23c241`），jittor-compat 为 `b7b64aa9`；原生参考为 PyTorch 2.11.0+cu126 与 safetensors 0.8.0。原生关闭 TF32，Jittor 使用 `cuda_kernel_math='strict'`，两个进程均使用 16 个主机线程，每轮同步并排除预热。测量日期 2026-11-06，设备为 NVIDIA RTX 4090（CUDA）与 AMD EPYC 7763（CPU）。

工作负载：`load_full` 为 `load_file(model, device=...)`；`load_touch` 在加载后对每个张量做归约，使零拷贝加载器也为实际读取字节计时；`save_bytes` 从设备常驻 state dict 调用 `save(...)`；`save_file` 用 `save_file` 写出同一 state dict；`slice_read` 通过 `safe_open().get_slice()` 读取 16 个张量各 128 行；`metadata` 读取全部张量描述符。`--warmup 2 --iterations 5`；表中为中位数，p90 与预热前冷启动单独保留在 JSON 中。抽样张量与文件逐字节比对，内存 `save()` 载荷解码后与源 state dict 比对。

比值 = Jittor 中位数 / PyTorch 中位数；大于 1 表示 Jittor 更慢。MB/s 按 1.503 GB 载荷（或实际读取的切片字节）计算。

本页使用的比较模式：

- **模式 A** —— 固定版本 Jittor 默认配置 vs 原生 PyTorch 默认配置（eager），不含候选补丁；Jittor 列即已发布框架（Jittor 2.0.2 + jittor-compat `b7b64aa9`）。
- **模式 B** —— 候选 jittor-compat 修复 vs 原生 PyTorch 默认配置（eager）。候选列**不是已发布的固定版本**，也不属于固定框架身份的证据。

### CPU

| 模式 | 工作负载 | Jittor | PyTorch | 比值 | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 1.114 s | 6.86 ms | 162× | 1350 | 219044 |
| A | `load_touch` | 1.123 s | 0.135 s | 8.30× | 1338 | 11104 |
| A | `save_bytes` | 3.180 s | 0.513 s | 6.20× | 473 | 2931 |
| A | `save_file` | 5.941 s | 2.798 s | 2.12× | 253 | 537 |
| A | `slice_read` | 0.402 s | 0.876 ms | 459× | 10.4 | 4791 |
| A | `metadata` | 0.195 s | 0.501 ms | 389× | — | — |

### CUDA（RTX 4090）

| 模式 | 工作负载 | Jittor | PyTorch | 比值 | Jittor MB/s | PyTorch MB/s |
|:---:|---|---:|---:|---:|---:|---:|
| A | `load_full` | 1.545 s | 0.336 s | 4.59× | 973 | 4469 |
| A | `load_touch` | 1.526 s | 0.338 s | 4.52× | 985 | 4450 |
| A | `save_bytes` | 2.815 s | 0.953 s | 2.95× | 534 | 1578 |
| A | `save_file` | 5.341 s | 2.748 s | 1.94× | 281 | 547 |
| A | `slice_read` | 0.269 s | 2.55 ms | 105× | 15.6 | 1644 |
| A | `metadata` | 0.158 s | 0.555 ms | 285× | — | — |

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

### 候选兼容层修复（模式 B；不是已发布固定版）

在同一节点上用作业级覆盖层测量了两项保持语义不变的 jittor-compat 改动：把安装包中的 `jittor` 复制到 `$STATE/candidate`，仅替换 `compat/torch/serialization/safetensors.py`，不修改 venv，也不对候选行声张固定版本的载荷身份；工具会记录覆盖层路径与兼容文件 SHA-256（`73253fda…0e553`）。改动让 `get_slice()` 只读取请求的字节区间，并让 bf16 在加载/保存时保持 16 位、不再经过 float32。上游提案：`uyzhang/jittor` PR #21。这些行属于模式 B；候选列不是已发布的固定版本。

| 模式 | 工作负载 | 固定版 Jittor | 候选修复 | PyTorch | 候选 vs 固定版 | 候选 vs PyTorch |
|:---:|---|---:|---:|---:|---:|---:|
| B | CUDA `load_full` | 1.545 s | 0.480 s | 0.336 s | 快 3.22× | 慢 1.43× |
| B | CUDA `load_touch` | 1.527 s | 0.494 s | 0.338 s | 快 3.09× | 慢 1.46× |
| B | CUDA `save_bytes` | 2.815 s | 1.371 s | 0.953 s | 快 2.05× | 慢 1.44× |
| B | CUDA `save_file` | 5.341 s | 3.731 s | 2.748 s | 快 1.43× | 慢 1.36× |
| B | CUDA `slice_read` | 0.2688 s | 4.23 ms | 2.55 ms | 快 63.6× | 慢 1.66× |
| B | CUDA `metadata` | 158.3 ms | 0.731 ms | 0.555 ms | 快 216× | 慢 1.32× |
| B | CPU `load_full` | 1.114 s | 0.484 s | 6.86 ms | 快 2.30× | 慢 70.6×（原生 mmap 为零拷贝） |
| B | CPU `load_touch` | 1.123 s | 0.509 s | 0.135 s | 快 2.21× | 慢 3.76× |
| B | CPU `save_bytes` | 3.180 s | 1.704 s | 0.513 s | 快 1.87× | 慢 3.32× |
| B | CPU `save_file` | 5.941 s | 3.959 s | 2.798 s | 快 1.50× | 慢 1.41× |
| B | CPU `slice_read` | 0.4018 s | 4.07 ms | 0.876 ms | 快 98.6× | 慢 4.65× |
| B | CPU `metadata` | 194.8 ms | 0.763 ms | 0.501 ms | 快 255× | 慢 1.52× |

候选修复保持载荷字节完全一致（`save()` SHA-256 相同），并通过 11 项切片/编码测试。仍然较慢的部分如实列出：原生 Rust 读取器依旧用 mmap 零拷贝提供元数据与切片，因此候选在 CUDA 上落后 1.3–1.7×（CPU 上 1.5–4.7×），CPU `load_full` 仍是物化与零拷贝的差异。复现方式为原命令加 `--candidate-overlay "$STATE/candidate"`（仅 Jittor 运行）。

### 结果解读

- **数据完全一致（模式 A 与模式 B）。** 抽样加载张量与文件字节一致，`save()` 在固定版与候选运行中都于两个后端产生相同载荷 SHA-256（`738abe64…4fbc703`），差异只在速度而不在数值。
- **CPU `load_full` 是零拷贝差异，不是拷贝速度差异。** 原生 CPU `load_file` 返回 mmap 支撑的张量，几乎不读取数据（219 GB/s 来自按需映射）；Jittor 必须物化自有张量。`load_touch` 让两个后端都实际读完所有字节，差距收窄到 8.3×。
- **部分加载的差距来自固定版本兼容层的实现。** shim 下 `safetensors` 由 jittor-compat 的纯 Python 读取器提供；其 `get_slice()` 调用 `_entry()`，每次访问都会打开文件并读取**整个张量**，而原生 Rust 读取器是惰性的、只读元数据。因此 `metadata` 与 `slice_read` 的差距随张量大小增长（311 个描述符中包含一个 311 MB 张量），而不是反映算术吞吐。
- **保存较慢源于 bf16 经过 float32。** 兼容层把 bf16 快照成 float32 再编码高 16 位；原生直接复制 bf16 字节。额外的主机转换解释了 2–6× 的保存差距。
- 上述兼容层差距由 `uyzhang/jittor` PR #21（惰性区间读取、bf16 直接传输）处理，实测效果即上表候选列。它属于 jittor-compat 的改动而非适配器改动，不属于本固定版本表所测范围。
