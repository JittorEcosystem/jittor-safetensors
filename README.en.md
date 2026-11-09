# jittor-safetensors

Pinned Safetensors integration and acceptance for Jittor compat. Keep the official `safetensors.torch` API, with original upstream tests, reproducible serialization benchmarks and hardware validation records.

[中文](README.md) · [Documentation](docs/index.en.md)

## Versions and status

| Component | Pinned version |
| --- | --- |
| Safetensors | 0.8.0 / `a406ca3` |
| Jittor core | 2.0.2 / `e9f936937565` (local integration) |
| jittor-compat | 2.0.2 / `e9f936937565` (local integration) |
| Python | 3.10+; current runner admits the official Linux x86_64 wheel |

See [support](docs/support.en.md) for devices and selected configurations. No private adapter is required; general compatibility fixes belong in the core repository.

## Start in three steps

1. Follow [quickstart](docs/quickstart.en.md) to create an isolated Jittor environment and enable the compat shim.
2. Use the official `from safetensors.torch import save_file, load_file` API.
3. Run [official tests](docs/testing.en.md) or [benchmarks](docs/benchmarks.en.md), writing results to an external state directory.

## Documentation

| Task | Document |
| --- | --- |
| Install and run | [Quickstart](docs/quickstart.en.md) |
| Official tutorials and APIs | [Upstream guide](docs/upstream-guide.en.md) |
| Tests and acceptance criteria | [Testing](docs/testing.en.md) |
| Hardware and execution records | [Support](docs/support.en.md) · [Validation](docs/validation.en.md) |
| Save/load performance | [Benchmarks](docs/benchmarks.en.md) |
| Update pinned releases | [Development](docs/development.en.md) |

```text
jittor_safetensors/  Pinned recipe package, no runtime patches
tools/              Tests, benchmarks, source checks and page generation
examples/           Runnable task examples
tests/              Acceptance tooling regressions
upstream/           Original snapshot, source lock and discovery catalog
support/            Test selections and execution records
docs/               Chinese and English documentation
```

Original tests and licenses are in `upstream/snapshot`; `upstream/lock.json` records source hashes and `support/results.json` holds auditable execution records. [Apache-2.0](LICENSE); [official project](https://github.com/huggingface/safetensors).
