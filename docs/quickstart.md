# 快速开始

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
