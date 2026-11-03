# Remote weight metadata inspection

Prepare [quickstart](../../docs/quickstart.en.md) and point at a safetensors checkpoint:

```bash
python examples/metadata/run.py --model /path/to/model.safetensors
```

Following the official tutorial, only two HTTP Range requests are sent: the 8-byte header length, then the JSON header. The example reports tensor names, dtypes, shapes and the parameter total, checks that every data offset stays inside the file, and compares the result field by field with the local header. The checkpoint stays outside the repository.
