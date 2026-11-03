# 开发

官方原文在 upstream/snapshot，lock.json 锁定完整所选源码及官方 wheel；catalog.json 从快照自动生成。更新版本需重新获取 release SHA、原件与许可证，运行 `python tools/upstream_inventory.py --update` 并审核差异。来源变化使旧结果失效。

support/results.json 保留实际执行记录；`python tools/collect_evidence.py --write --host-passed <N> <原始证据文件>` 逐条校验后按任务/后端/设备替换对应行，并登记 host tests 通过数。用 `python tools/support_matrix.py --write` 同时生成两种语言的支持表和验证章节。禁止手改生成状态。提交前运行 host tests、两项一致性检查与 `python -m build`。

不要添加空 adapter；先复现缺口，通用计算与 Torch 行为修复回 Jittor 主仓。

`support/framework-runtime.json` 分别锁定 Jittor 核心与 jittor-compat 经源码逐字节核对的安装文件清单；执行前后拒绝新增、丢失或变更文件。

安装固定 wheel 后运行 `python tools/lock_framework.py --source-repository "$JITTOR_SOURCE" --write`；工具读取固定提交的 Git 原件，逐字节比较每个已安装运行时文件后生成锁。去掉 `--write` 可仅校验。

`support/tasks.json` 的键顺序是唯一维护的任务优先级：单测第一，随后是核心常用链路，再到专项集成和性能任务。两种语言的支持表与验证页遵循同一顺序。新增任务需在审查时明确排位，不按路径、译名或验证状态排序。
