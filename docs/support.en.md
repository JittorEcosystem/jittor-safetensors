# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Tasks are ordered by recommended implementation priority; start from the top. Click a device status to see selected configurations and results.

[Validation records](validation.en.md) · [Acceptance and reproduction](testing.en.md#acceptance)

| Task | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | [Partially verified](validation.en.md#unit-tests)<br>3 selected nodes | [Unverified](validation.en.md#unit-tests) | [Unverified](validation.en.md#unit-tests) | [Unverified](validation.en.md#unit-tests) |
| [Tensor serialization and loading](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#usage) | [Partially verified](validation.en.md#roundtrip)<br>1 selected configurations | [Partially verified](validation.en.md#roundtrip)<br>1 selected configurations | [Unverified](validation.en.md#roundtrip) | [Unverified](validation.en.md#roundtrip) |
| [Lazy tensor-slice loading](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx#load-tensors) | [Partially verified](validation.en.md#partial-loading)<br>1 selected configurations | [Partially verified](validation.en.md#partial-loading)<br>1 selected configurations | [Unverified](validation.en.md#partial-loading) | [Unverified](validation.en.md#partial-loading) |
| [Shared-weight model save and restore](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx) | [Partially verified](validation.en.md#shared-weights)<br>1 selected configurations | [Partially verified](validation.en.md#shared-weights)<br>1 selected configurations | [Unverified](validation.en.md#shared-weights) | [Unverified](validation.en.md#shared-weights) |
| [Remote weight metadata inspection](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/metadata_parsing.mdx) | [Partially verified](validation.en.md#metadata)<br>1 selected configurations | [Not applicable](validation.en.md#metadata) | [Not applicable](validation.en.md#metadata) | [Not applicable](validation.en.md#metadata) |
| [Model weight format conversion](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/convert-weights.md) | [Partially verified](validation.en.md#conversion)<br>1 selected configurations | [Not applicable](validation.en.md#conversion) | [Not applicable](validation.en.md#conversion) | [Not applicable](validation.en.md#conversion) |
| [Model weight loading benchmark](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/speed.mdx) | [Partially verified](validation.en.md#loading-benchmark)<br>1 selected configurations | [Partially verified](validation.en.md#loading-benchmark)<br>1 selected configurations | [Unverified](validation.en.md#loading-benchmark) | [Unverified](validation.en.md#loading-benchmark) |
