# 快速开始

当前工作分支固定到本地集成提交。请先使用文末的本地 wheel 交付步骤；随附源码归档、Git 增量 bundle 和清单保留完整源码身份。

需要 C++ 编译器与当前 Python 完整开发头文件。首次运行会编译 Jittor。CPU 为默认，状态与编译缓存保存在外部目录，`STATE` 可覆盖。

```bash
git clone git@github.com:JittorEcosystem/jittor-safetensors.git
cd jittor-safetensors
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[candidate,test]'
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-safetensors}"
mkdir -p "$STATE/cache" "$STATE/tmp"
export JITTOR_HOME="$STATE/cache"
export TMPDIR="$STATE/tmp"
export XDG_CACHE_HOME="$STATE/xdg"
mkdir -p "$XDG_CACHE_HOME"
export JT_BACKEND=cpu
export CUDA_VISIBLE_DEVICES=""
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1
python tools/run_upstream_tests.py --backend jittor --evidence "$STATE/official.json"
```

独立原生参考环境只安装 `.[test]` 和原生 PyTorch，不继承 shim 环境变量。序列化沿用官方 API，详见[上游指南](upstream-guide.md)。

## Ascend NPU

导入 Jittor 前先加载 CANN 工具链环境，使 ACL 后端完成注册；Jittor 与原生参考都使用 `ascend` 设备：

```bash
source "$ASCEND_TOOLKIT_HOME/set_env.sh"
python tools/run_workflow.py --task roundtrip --backend jittor --device ascend --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-jittor.json"
python tools/run_workflow.py --task roundtrip --backend torch  --device ascend --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-torch.json"
```

Jittor 运行把 `npu` 放置记录为 `ascend` 设备，并用 `npu-smi` 读到的物理芯片名绑定证据。原生参考需要在自己的环境中安装 `torch_npu`；只有两次运行在所有正确性字段上一致时，证据才计入验证。

## 本地 wheel 交付

尚未发布的框架集成提交可以通过源码与 wheel 交付。使用此类交付时，应先准备固定上游依赖的独立环境，再运行交付目录的 `install.py` 安装随附 core/compat 与集成 wheel，并加载其 `activate.sh`。安装器校验产物哈希，避免解析尚未发布的 GitHub 源码 URL。源码身份以本仓兼容性配置中的完整提交及 Git 派生的运行时锁为准。
