# Development

Original sources live in upstream/snapshot; lock.json pins the complete selected source and official wheel, and catalog.json is derived from the snapshot. Updating a version requires a release SHA, original sources/licenses, `python tools/upstream_inventory.py --update` and diff review. Source changes invalidate prior results.

support/results.json retains actual execution records. `python tools/collect_evidence.py --write --host-passed <N> <raw evidence files>` validates each raw record against the lock, replaces the row for the same task, backend and device, and records the passing host-test count. Run `python tools/support_matrix.py --write` to generate both languages of support and validation pages. Do not edit generated statuses. Before committing run host tests, both consistency checks and `python -m build`.

Do not add a placeholder adapter: reproduce a gap first and fix general computation/Torch semantics in the Jittor core repository.

`support/framework-runtime.json` pins the source-verified installed file inventories of Jittor core and jittor-compat separately. Runtime checks reject added, removed or changed files before and after execution.

After installing the pinned wheels, run `python tools/lock_framework.py --source-repository "$JITTOR_SOURCE" --write`. It reads the exact pinned Git objects, compares every installed runtime file byte-for-byte and regenerates the framework lock. Omit `--write` to verify it.

`support/tasks.json` key order is the single maintained task priority: unit tests first, then core/common workflows, followed by specialized integrations and performance work. Both languages of the support and validation pages follow this order. Place new tasks explicitly during review; do not sort by path, translated title or verification status.
