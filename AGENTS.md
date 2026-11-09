# Repository rules

Synchronize main before editing; preserve local changes. Keep official source bytes and licenses unchanged. Generic tensor behavior belongs in Jittor or jittor-compat; this recipe contains no adapter. CPU and accelerator claims require actual execution and independent reference evidence. Run host tests, inventory/support consistency and packaging checks before committing. Store logs, model files and compilation caches outside the checkout. Keep Chinese and English documentation paired. Generate support/validation with tools/support_matrix.py; retain stable task anchors, unit tests first and per-device evidence links. Stage explicit files only.

Follow the vLLM reader template: one unit-test row first, then an official task/example link; use the source-locked official API tutorial when upstream has no standalone examples. Keep bilingual labels only in `support/tasks.json`. Every row links four device states to task-first validation tables; selected subsets display partial verification. Put detailed execution records after task tables, preserve original evidence, and reject stale generated pages.

- `support/tasks.json` key order is the sole maintained implementation-priority order. Keep unit tests first, then core everyday workflows before specialized integrations and performance tasks. Both support and validation pages use that order in both languages. Do not sort by path, label or verification status; explicitly place every new task in the reviewed order.

- Review every source-locked task tutorial: separate partial loading, shared weights, metadata, conversion and speed from ordinary roundtrip. CPU/GPU or model variants stay in one task. New task kinds cannot inherit roundtrip or unit-test evidence. Keep API reference pages as reference links rather than one task per function.

## Git identity and integration

- Before each task, fetch origin/main and integrate it in a clean task worktree; preserve existing changes. Recheck main before merging.
- New commits use user.name=changgaoqin and user.email=120615472+changgaoqin@users.noreply.github.com. Preserve existing authors and commit identities.
- Use codex/ task branches. After the applicable tests and required checks pass, merge into main through a PR and push as changgaoqin; follow branch protections and do not force-push. The user has authorized this normal integration flow.
- Do not push any branch or tag to Jittor/jittor. Keep unpublished core work local unless the user explicitly authorizes a separate publication target.
