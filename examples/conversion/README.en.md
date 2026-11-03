# Model weight format conversion

Prepare [quickstart](../../docs/quickstart.en.md) and point at a safetensors checkpoint:

```bash
python examples/conversion/run.py --model /path/to/model.safetensors --output "$STATE/weights.bin"
```

This follows the local path of the official `convert.py`: load the pickled `.bin`, convert with `save_file`, then read the result back. A backend-independent digest over names, dtypes, shapes and every value must be identical for the source, the converted file and the re-read file. The `.bin` output must not exist and must live outside the repository.
