# 协作规范

适用于仓库内所有成员。规则来源：《深度学习》课程期末项目指导书、
《Python 与 GitHub 工程代码规范》以及仓库内的团队分工表。

## 1. 分支与提交

- `main` 始终可运行，禁止直接 push；所有改动从最新 `main` 拉短分支。
- 分支前缀按成员：`jia/`、`yi/`、`bing/`，例如 `jia/selection-diagnostics`。
- 提交格式：`type(scope): summary`，type 取 `feat/fix/docs/test/refactor/perf/ci/chore`。
- 一次提交只解决一个逻辑问题；禁止“update”“修改一下”这类无法说明变化的消息。

## 2. Issue 与 PR

1. 跨文件、跨模块的改动先建 Issue，写清背景、目标、验收条件、负责人与复核人。
2. 从最新 `main` 创建分支，小步提交后推送。
3. 创建 PR 并关联 Issue；正文写变更内容、验证方法、结果影响与风险。
4. 必须满足：CI 绿 + 至少 1 个非作者 Approve + 无冲突，使用 Squash merge。
5. 作者不得自审自 merge；`cli.py`、`config.py`、`README.md` 的改动需要另外两人都看。
6. 合并后删除分支；涉及配置或命令变化的，同步更新 README 与 `docs/experiments.md`。

## 3. 本地提交前检查

```powershell
ruff format .
ruff check .
pytest -q
ruff format --check .
```

四项全部通过才允许推送；CI 与本命令保持一致。

## 4. 代码归属边界

按目录硬性划分，避免两人同时改同一文件：

| 路径 | 负责人 |
| --- | --- |
| `features.py`、`selectors.py`、`metrics.py`、`diagnostics.py`、`utils.py` | 甲 |
| `config.py`、`train.py`/`fixmatch.py`、`evaluate.py`、`cli.py` | 乙 |
| `scripts/summarize.py`、`scripts/plot_*.py`、`paper/`、notebooks | 丙 |
| `configs/`、`docs/course_deviations.md` | 乙 |
| `README.md`、`docs/architecture.md`、`docs/env.md`、`.github/` | 甲 |

需要改他人文件时，先开 Issue 说明原因，由文件负责人修改或明确授权。

## 5. 实验与数据纪律

- 选择种子与训练种子分开记录，主结果每个设置至少 3 个种子并报告均值 ± 标准差。
- 测试集不得用于选样、调参、阈值确定或早停。
- 数据、特征、权重、训练产物不入库；只提交脚本、配置、索引与汇总结果。
- 主表数字必须由脚本从 `metrics.json` 生成，追溯不到原始结果的数字不得进入论文。

## 6. 偏离官方实现的处理

任何偏离指导书或官方代码的决定，需至少 2 人同意，并在
`docs/course_deviations.md` 记录：改了什么、为什么、对结果可比性的影响。
