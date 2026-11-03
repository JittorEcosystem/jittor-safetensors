# Model weight loading benchmark

Prepare [quickstart](../../docs/quickstart.en.md) and point at a safetensors checkpoint:

```bash
python examples/loading-benchmark/run.py --model /path/to/model.safetensors \
    --workdir "$STATE/bench" --warmup 1 --iterations 5
```

Following the official speed tutorial, this compares `safetensors.torch.load_file` with `torch.load` on the same checkpoint. It writes a pickle `.bin`, checks that every value matches between formats, then warms up and records all timings, the median, device placement and peak memory. Pass `--device cuda` for an accelerator run; the script sets `SAFETENSORS_FAST_GPU`.
