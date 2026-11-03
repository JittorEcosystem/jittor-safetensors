# Testing and acceptance

Prepare [quickstart](quickstart.en.md), then run `python tools/run_upstream_tests.py --backend jittor --evidence "$STATE/official.json"`. Use `--backend torch` in an independent native environment. The default selection contains three CPU nodes: serialized bytes, in-memory roundtrip and zero-sized tensors. Append other original snapshot node IDs to select more tests.

The runner verifies complete source/wheel inventories, stages original tests and data outside the checkout, isolates plugin settings and records setup/call/teardown per node. All-skip/xfail runs do not pass. Raw records cannot be overwritten.

<a id="acceptance"></a>
## Acceptance criteria

- Unverified: matching evidence or acceptance depth is missing. Failed means the selected configuration ran and failed; blocked means an environmental prerequisite is missing; not applicable requires a reason.
- L1: the official API runs on the actual device. CPU/CUDA/ROCm/Ascend require independent acceptance; real tensor placement and zero fallback are prerequisites at every level.
- L2: independent same-version PyTorch with identical inputs/seed/dtype/device. Storage checks keys, shapes, dtypes, values and file bytes; backward is not applicable to storage. Differentiable computations compare outputs/loss and all relevant input/parameter gradients, including None/zero/NaN/Inf masks, using declared finite dtype-specific atol/rtol.
- L3: training/restoration claims add multistep loss, parameter and optimizer trajectories plus checkpoint restore.
- L4: warmed-up, synchronized realistic workloads with speed and peak memory against a declared threshold.

Preselect a runnable model/data size, dtype, device, tolerances and target level per task; compare the identical native configuration. Unselected scripts and unavailable hardware stay unverified and do not block runnable configurations. Record actual placement for each accepted node; acceptance depth follows its assertions and corresponding reference evidence.

Tooling regressions: `python -m pytest -q tests`; source and generated pages: `python tools/upstream_inventory.py`, `python tools/support_matrix.py`.

## Task granularity and priority

Tasks follow independent official tutorial workflows: tensor save/load, lazy slices, shared-weight models, metadata inspection, weight conversion and loading benchmarks. Everyday I/O comes first and performance last; roundtrip evidence applies only to its own task.
