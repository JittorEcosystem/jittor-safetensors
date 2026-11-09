# Quickstart

Install a C++ compiler and complete development headers for the active Python. Jittor compiles on first use. CPU is the default; state and compilation caches live outside the checkout, configurable with `STATE`.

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

Create a separate native reference environment with `.[test]` and native PyTorch, without shim environment variables. Serialization uses the official API; see the [upstream guide](upstream-guide.en.md).

## Ascend NPU

Source the CANN toolkit environment before importing Jittor so the ACL backend is registered, then select `ascend` for both the shim and the native reference:

```bash
source "$ASCEND_TOOLKIT_HOME/set_env.sh"
python tools/run_workflow.py --task roundtrip --backend jittor --device ascend --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-jittor.json"
python tools/run_workflow.py --task roundtrip --backend torch  --device ascend --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-torch.json"
```

The Jittor run records `npu` placements as the `ascend` device and binds evidence to the physical chip name read from `npu-smi`. The native reference needs `torch_npu` in its own environment; evidence only counts when both runs agree on every correctness field.
