# Shared-weight model save and restore

Prepare [quickstart](../../docs/quickstart.en.md), then run:

```bash
python examples/shared-weights/run.py --output "$STATE/shared.safetensors"
```

The tutorial's `b = a` tied Linear is saved and restored with `save_model`/`load_model`. The file keeps only `a.weight`/`a.bias` and records the dropped `b.*` aliases as metadata; loading rebuilds the alias and shared storage, and both forward outputs match exactly. The output file must not already exist.
