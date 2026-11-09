# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Click a device status to see selected configurations and results.

[Validation records](validation.en.md) · [Acceptance and reproduction](testing.en.md#acceptance)

| Task | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | [Verified](validation.en.md#unit-tests)<br>3 selected nodes | [Not applicable](validation.en.md#unit-tests) | [Not applicable](validation.en.md#unit-tests) | [Not applicable](validation.en.md#unit-tests) |
| [Tensor serialization and loading](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage) | [Verified](validation.en.md#roundtrip)<br>1 selected configuration | [Verified](validation.en.md#roundtrip)<br>1 selected configuration | [Unverified](validation.en.md#roundtrip) | [Verified](validation.en.md#roundtrip)<br>1 selected configuration |
| [Lazy tensor-slice loading](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors) | [Verified](validation.en.md#partial-loading)<br>1 selected configuration | [Verified](validation.en.md#partial-loading)<br>1 selected configuration | [Unverified](validation.en.md#partial-loading) | [Verified](validation.en.md#partial-loading)<br>1 selected configuration |
| [Shared-weight model save and restore](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx) | [Verified](validation.en.md#shared-weights)<br>1 selected configuration | [Verified](validation.en.md#shared-weights)<br>1 selected configuration | [Unverified](validation.en.md#shared-weights) | [Verified](validation.en.md#shared-weights)<br>1 selected configuration |
| [Remote weight metadata inspection](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx) | [Verified](validation.en.md#metadata)<br>1 selected configuration | [Not applicable](validation.en.md#metadata) | [Not applicable](validation.en.md#metadata) | [Not applicable](validation.en.md#metadata) |
| [Model weight format conversion](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md) | [Verified](validation.en.md#conversion)<br>1 selected configuration | [Not applicable](validation.en.md#conversion) | [Not applicable](validation.en.md#conversion) | [Not applicable](validation.en.md#conversion) |
| [Model weight loading benchmark](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx) | [Verified](validation.en.md#loading-benchmark)<br>1 selected configuration | [Verified](validation.en.md#loading-benchmark)<br>1 selected configuration | [Unverified](validation.en.md#loading-benchmark) | [Verified](validation.en.md#loading-benchmark)<br>1 selected configuration |
