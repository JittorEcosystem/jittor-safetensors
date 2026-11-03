# Lazy tensor-slice loading

Prepare [quickstart](../../docs/quickstart.en.md), then run:

```bash
python examples/partial-loading/run.py --output "$STATE/partial.safetensors"
```

The official `safe_open` `get_slice` path reads only `embedding[:, :2]` plus the whole `attention` tensor, checks both against the values that were saved, and records the file hash. The output file must not already exist.
