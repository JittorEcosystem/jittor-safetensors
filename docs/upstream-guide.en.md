# Upstream guide

Use the pinned [getting-started example](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/index.mdx), [Torch API](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/api/torch.mdx) and [shared-weight guide](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/docs/source/torch_shared_tensors.mdx). Enable the Jittor compat shim as the integration step.

This upstream snapshot has no standalone examples directory. The save/load task uses the official API through this repository’s benchmark tool. The discovery catalog lists original test nodes and guides; test counts are not a support rate.

[Runnable save/load example](../examples/roundtrip/README.en.md)
