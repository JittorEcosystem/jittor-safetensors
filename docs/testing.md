# 测试与验收

先按[快速开始](quickstart.md)准备环境，再运行 `python tools/run_upstream_tests.py --backend jittor --evidence "$STATE/official.json"`。独立原生环境改为 `--backend torch`。默认精选三个 CPU 节点：序列化字节格式、内存读写、零尺寸张量。可在命令尾部指定快照中的其他官方节点。

工具校验官方源码及安装 wheel 完整文件，复制原文 tests 与 data 到外部临时目录，隔离插件配置，记录每节点 setup/call/teardown。全部 skip/xfail 不能视为通过。原始记录不可覆盖。

<a id="workflows"></a>
## 教程工作流

独立教程由 `examples/<task>/run.py` 实现，并由 `tools/run_workflow.py` 在真实设备执行，复用源码/wheel 校验、框架字节锁与 fallback 计数：

```bash
python tools/run_workflow.py --task roundtrip --backend jittor --warmup 0 --iterations 1 --evidence "$STATE/roundtrip-file.json"
```

原生对照在独立环境改用 `--backend torch`，不得继承 shim。文件级示例调用官方 `save_file`/`load_file`，记录文件字节哈希、设备放置与实测耗时；后续任务沿用同一入口，模型任务追加 `--model`。

原始记录写入状态目录后，用 `python tools/collect_evidence.py --write <证据文件...>` 校验并登记到 `support/results.json`，再运行 `python tools/support_matrix.py --write` 生成支持与验证页面。同一任务、后端与设备的新记录替换旧行；`--device cuda` 的记录只有在相同设备的独立原生对照一致时才计为部分验证。

<a id="acceptance"></a>
## 验收标准

- 验证：在声明的代表性配置与设备范围内，官方 API 在真实设备执行成功，且相同配置的独立原生参考逐项一致；未声明配置不计入。
- 未验证：没有匹配证据或验收深度不足；失败指选定配置确实执行失败，阻塞指缺少环境条件，不适用需说明原因（如主机侧任务）。无可用加速器硬件记作未验证，不阻塞其他设备。
- 每个设备单元按自身证据判定；CPU/CUDA 在各自声明配置完全覆盖时即为验证。
- L1：官方 API 在真实设备执行成功。CPU/CUDA/ROCm/Ascend 分别验收，设备实际放置和零 fallback 是每层前提。
- L2：独立同版本 PyTorch、相同输入/seed/dtype/设备对照。序列化比较 keys、shape、dtype、逐值及文件字节；反向传播不适用于存储操作。涉及可微运算时，比较输出/损失和所有相关输入及参数梯度，包含 None/零/NaN/Inf 掩码，声明每 dtype 的有限 atol/rtol。
- L3：若宣称训练或恢复，增加多步损失、参数、优化器轨迹与 checkpoint 恢复。
- L4：相同配置预热/同步、现实规模速度与峰值内存，预先声明性能门槛。

每任务预选当前设备能运行的模型/数据规模、dtype、设备、容差和目标等级；只对相同配置作原生参考。未选脚本保留未验证；不可用硬件记为未验证，不阻塞可运行配置。每个被验收节点需记录实际设备放置，等级依据节点断言及对应对照证据确定。

维护工具回归：`python -m pytest -q tests`；源码与生成页：`python tools/upstream_inventory.py`、`python tools/support_matrix.py`。

## 任务粒度与优先级

任务按官方教程中的独立工作流划分：张量保存与加载、按需切片、共享权重模型、元数据读取、权重转换与加载测速。常用读写优先，性能任务最后；普通 roundtrip 的结果仅属于该任务，不授予其他工作流支持。

框架重新固定后，安装依赖、源码锁和运行记录必须对应同一提交。历史证据保留在本仓先前 Git 提交中；当前支持页仅由当前验收规则接受的记录生成。纯数据或存储任务继续按实际工作流判断设备适用性。

[旧框架证据归档](../support/prior-framework-evidence.json)保留上游 main 新增的昇腾记录、原始核心版本与原始结果文件哈希；这些记录需要在当前 pin 上重新执行后，才能授予当前设备验收。
