# Testing and acceptance

Prepare [quickstart](quickstart.en.md), then run `python tools/run_upstream_tests.py --backend jittor --evidence "$STATE/official.json"`. Use `--backend torch` in an independent native environment. The default selection contains three CPU nodes: serialized bytes, in-memory roundtrip and zero-sized tensors. Append other original snapshot node IDs to select more tests.

The runner verifies complete source/wheel inventories, stages original tests and data outside the checkout, isolates plugin settings and records setup/call/teardown per node. All-skip/xfail runs do not pass. Raw records cannot be overwritten.

<a id="workflows"></a>
## Tutorial workflows

Independent tutorials are implemented by `examples/<task>/run.py` and executed on the real device by `tools/run_workflow.py`, which reuses the source/wheel checks, framework byte locks and fallback counters:

```bash
python tools/run_workflow.py --task roundtrip --backend jittor --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-file.json"
```

Use `--backend torch` in an independent native environment for the reference; it must not inherit the shim. The file-level example calls the official `save_file`/`load_file`, recording the file byte hash, device placement and measured duration. Later tasks reuse this entry point and add `--model` for checkpoint-based workflows.

After a run, register the raw record from the state directory with `python tools/collect_evidence.py --write <evidence files...>` and regenerate both pages with `python tools/support_matrix.py --write`. A new record replaces the row for the same task, backend and device; a `--device cuda` record only counts as partially verified when the matching independent native reference agrees on that device.

<a id="acceptance"></a>
## Acceptance criteria

- Verified: within the declared representative configuration and device scope, the official API runs on the actual device and an independent native reference of the identical configuration agrees item by item; undeclared configurations do not count.
- Unverified: matching evidence or acceptance depth is missing. Failed means the selected configuration ran and failed; blocked means an environmental prerequisite is missing; not applicable requires a reason (for example a host-side task). Missing accelerator hardware is unverified and does not block other devices.
- Each device cell is judged by its own evidence; CPU/CUDA are verified when their declared configuration is fully covered.
- L1: the official API runs on the actual device. CPU/CUDA/ROCm/Ascend require independent acceptance; real tensor placement and zero fallback are prerequisites at every level.
- L2: independent same-version PyTorch with identical inputs/seed/dtype/device. Storage checks keys, shapes, dtypes, values and file bytes; backward is not applicable to storage. Differentiable computations compare outputs/loss and all relevant input/parameter gradients, including None/zero/NaN/Inf masks, using declared finite dtype-specific atol/rtol.
- L3: training/restoration claims add multistep loss, parameter and optimizer trajectories plus checkpoint restore.
- L4: warmed-up, synchronized realistic workloads with speed and peak memory against a declared threshold.

Preselect a runnable model/data size, dtype, device, tolerances and target level per task; compare the identical native configuration. Unselected scripts stay unverified; unavailable hardware is unverified and does not block runnable configurations. Record actual placement for each accepted node; acceptance depth follows its assertions and corresponding reference evidence.

Tooling regressions: `python -m pytest -q tests`; source and generated pages: `python tools/upstream_inventory.py`, `python tools/support_matrix.py`.

## Task granularity and priority

Tasks follow independent official tutorial workflows: tensor save/load, lazy slices, shared-weight models, metadata inspection, weight conversion and loading benchmarks. Everyday I/O comes first and performance last; roundtrip evidence applies only to its own task.

After a framework re-pin, installation dependencies, source locks and execution records must identify the same revision. Historical evidence remains in prior Git revisions; current support pages are generated from records accepted by the current validation rules. Device applicability follows the actual data or storage workflow.

The [prior-framework evidence archive](../support/prior-framework-evidence.json) retains upstream main's additional Ascend records with their original core pins and results-file hash. They require a new run on the current pin before granting current-device acceptance.
