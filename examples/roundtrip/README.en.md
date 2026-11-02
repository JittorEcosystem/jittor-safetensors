# Tensor save and load

Prepare [quickstart](../../docs/quickstart.en.md), then run:

```bash
python examples/roundtrip/run.py --output "$STATE/example.safetensors"
```

Native PyTorch and Jittor compat use the same official API. The example saves CPU float32 3×4 weights and checks exact reloaded values. The output file must not already exist.
