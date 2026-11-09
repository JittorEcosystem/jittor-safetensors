# jittor-safetensors

Safetensors 在 Jittor compat 上的固定版本接入与验收仓库：保留官方 `safetensors.torch` API，提供原文官方测试、可复现序列化测速和硬件验证记录。

[English](README.en.md) · [文档](docs/index.md)

## 版本与状态

| 组件 | 固定版本 |
| --- | --- |
| Safetensors | 0.8.0 / `a406ca3` |
| Jittor core | 2.0.2 / `367faf24d102`（本地集成提交） |
| jittor-compat | 2.0.2 / `367faf24d102`（本地集成提交） |
| Python | 3.10+；当前执行器验证 Linux x86_64 官方 wheel |

芯片与选定配置见[支持范围](docs/support.md)。本仓库无需私有 adapter；通用兼容修复回主仓。

## 三步开始

1. 按[快速开始](docs/quickstart.md)建立独立 Jittor 环境并启用 compat shim。
2. 使用官方 `from safetensors.torch import save_file, load_file`。
3. 执行[官方单测](docs/testing.md)或[测速](docs/benchmarks.md)，结果保存到外部状态目录。

## 文档

| 任务 | 文档 |
| --- | --- |
| 安装与首次运行 | [快速开始](docs/quickstart.md) |
| 官方教程与 API | [上游指南](docs/upstream-guide.md) |
| 单测与验收标准 | [测试](docs/testing.md) |
| 芯片与验证记录 | [支持](docs/support.md) · [验证](docs/validation.md) |
| 序列化/加载性能 | [测速](docs/benchmarks.md) |
| 更新固定版本 | [开发](docs/development.md) |

```text
jittor_safetensors/  固定配方包，无运行时补丁
tools/              测试、测速、源码校验及文档生成
examples/           可运行任务示例
tests/              验收工具回归
upstream/           官方原文快照、来源锁与发现目录
support/            测试选择与执行记录
docs/               中英文使用文档
```

官方测试与许可证保留在 `upstream/snapshot`；`upstream/lock.json` 记录来源及哈希，`support/results.json` 保存可审核执行记录。[Apache-2.0](LICENSE)；[官方项目](https://github.com/huggingface/safetensors)。
