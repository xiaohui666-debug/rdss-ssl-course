# 协作记录：Issue ↔ PR ↔ 提交 对照与直推补救

> 依据：《人工智能》课程期末项目 Python 与 GitHub 工程代码规范（仓库外 `课程期末项目_Python_GitHub工程代码规范 - 副本.pdf`，19 页）
> 覆盖范围：§1–§8 为 2026-12-08 的首次登记（当时截至 `45e3a44`）；其后的提交、分支清理与标签冻结见 §9（截至 2026-12-31 收尾）
> 维护人：乙（模型与训练）；分工见 §3

## 1. 规范到底要求什么

规范**没有**要求「每条 commit 配一个 Issue 和 PR」。它要求的是按**任务（逻辑工作单元）**走流程：

| 规范位置 | 原文要点 |
| --- | --- |
| p.1 基本原则 | “使用分支与 Pull Request 完成协作，**不直接在 main 上堆叠开发提交**”；“提交必须**小而清晰**，PR 必须说明做了什么、如何验证、是否影响结果” |
| p.11 §7.1 分支策略 | “所有新工作从最新 main 创建**短生命周期分支**，通过 Pull Request 合并。main 上应始终保留可运行版本。” |
| p.12 §7.2 提交信息 | “`type(scope): summary`”；“**一次提交只解决一个逻辑问题**” |
| p.12 §7.3 PR 流程 | ① 创建或认领 Issue（目标、验收条件、负责人）② 从最新 main 建分支，**小步开发并提交** ③ 建 PR，标题表达结果、正文关联 Issue ④ 填变更/验证/结果影响/风险 ⑤ CI 通过 + 审查 ⑥ Squash merge ⑦ 合并后删分支 |
| p.13 §8.3 Issue 与项目管理 | “任务用 Issue 表达，至少包含背景、目标、验收条件、负责人和截止时间”；“团队分工以 **Issue、PR 和提交记录** 为主要证据” |
| p.18 验收表 | “Git 历史：提交清楚，**使用分支和 PR**，团队贡献可追踪”；末句“任何‘必须’项未满足，都应在提交说明中明确，并给出**补救计划**” |

因此正确粒度是：**一个任务 = 1 个 Issue + 1 条短分支 + 若干小 commit + 1 个 PR（squash 成 1 条 main 提交）**。§7.3 第 ② 步的“小步开发并提交”本身就说明一个 PR 里可以有多条 commit。

## 2. 一句话结论

- 主流程**合规**：12 个 Issue 全部关闭，12 个 PR 全部 merged，**75 条 commit 经 12 个 PR squash 成 12 条 main 提交**。
- 有 1 个 PR（#18）正文未关联 Issue。
- 有 **4 条提交直接推到 main**（12-08 收尾阶段，均为文档改动），违反 p.1「不直接在 main 上堆叠开发提交」。登记与补救见 §5、§7。
- 不追溯改写历史：force-push / rebase 会破坏 PR 记录与 CI 关联，反而伤害“可追踪”这一验收点。

## 3. 分工（2026-12-07 确认）

| 成员 | 职责 |
| --- | --- |
| 甲 | 数据与评测（数据卡、划分、test 集规范） |
| 乙 | 模型与训练（选择器、FixMatch 训练、主矩阵与消融、结果与台账） |
| 丙 | 汇总脚本、开销与误差分析、**图表与稿件** |

## 4. Issue ↔ PR ↔ 合并提交 对照表

| Issue | PR | 来源分支 | PR 内 commit | 合并日 | main 上的 squash 提交 |
| --- | --- | --- | --- | --- | --- |
| #1、#2 | #3 | `fix/repo-standards` | 6 | 12-01 | `e190e68` fix: restore result tracking and complete evaluation metrics |
| #4 | #5 | `feat/clip-features` | 1 | 12-01 | `1f12626` feat(features): switch to official CLIP ViT-B/32 feature extractor |
| #6 | #7 | `jia/selection-diagnostics` | 2 | 12-01 | `0d524bc` feat(select): add selection diagnostics and harden index loading |
| #8 | #9 | `chore/remove-bundle` | 1 | 12-01 | `586830c` chore(repo): drop accidentally committed git bundle |
| #10 | #11 | `fix/cli-download-seed` | 1 | 12-01 | `b631098` fix(cli): skip seed parsing for download-data subcommand |
| #12 | #13 | `docs/env-and-feature-dim` | 2 | 12-01 | `28095e2` docs: correct CLIP feature dim to 768 and record container env |
| #14 | #15 | `jia/rdss-gkhr` | 5 | 12-01 | `927adda` Jia/rdss gkhr |
| #16 | #17 | `feat/m1000-indices` | 7 | 12-02 | `405badf` Feat/m1000 indices |
| **（缺）** | #18 | `docs/handover-and-readme` | 1 | 12-02 | `58937d4` docs: add handover record, team roles and AI usage note |
| #19 | #20 | `feat/train-loop-prep` | 4 | 12-02 | `5339ed1` feat(train): 训练前置——mu/num_workers 可配、DataLoader 可复现、矩阵脚本支持跳过选样 |
| #21 | #22 | `feat/train-history-logging` | 8 | 12-02 | `83e0461` 训练配方定版（μ=1 + 2^18 步）与复现基座入库、选样对拍 |
| #23 | #24 | `fix/results-provenance` | 37 | 12-08 | `9a93b25` 补充实验支持：α 消融、选择端分析与模型端误差分析 |

说明：

- #3 同时关闭 #1 与 #2：两者同属“恢复结果追踪 + 评估指标补全”这一逻辑单元，合并处理不算混装（§7.2 禁止的是重构 / 功能 / 全库格式化混在一条提交）。
- #24 的 37 条 commit 是跨多天累积的实验支持工作，squash 后 main 上只留 1 条，符合 §7.3 第 ⑥ 步。
- **#18 未关联 Issue**：内容是交接记录、角色分工与 AI 使用说明，当时按“文档一次性补充”处理，没有先开 Issue。这属于流程缺口，登记在此，不再追补一个假 Issue。

## 5. 未经 PR 的提交（登记 + 补救）

`main` 上 17 条提交里，12 条来自 PR，5 条不是：

| 提交 | 时间 | 内容 | 性质 |
| --- | --- | --- | --- |
| `c915bc1` | 12-01 | `chore: initial repository scaffold` | 建仓初始提交，早于流程建立，属**可豁免**（此时还没有 Issue/PR 机制可用） |
| `f620867` | 12-08 10:49 | `docs(handoff): 交接成员丙的图表与稿件收尾清单` | **直推** |
| `3d03392` | 12-08 10:59 | `docs(plan): 三遍核对后修剪论文事实表并订正统计口径` | **直推** |
| `ddc647d` | 12-08 11:02 | `docs(handoff): 去掉已合并分支名引用，仅保留 commit 号` | **直推** |
| `45e3a44` | 12-08 11:06 | `build(env): 入库 requirements-lock.txt（训练容器 pip freeze 快照，67 个包，含 Python/torch/CUDA/GPU 与复现步骤）` | **直推** |

为什么是直推（如实记录，不美化）：

1. **时间点**：四条集中在 12-08 10:49–11:06，是“论文按分工移交丙、交付物收窄为两份文档”的收尾窗口，同期还在等 m=250 的 α 复现结果。
2. **内容性质**：全部是 `docs/`、`requirements-lock.txt`、`README.md` 行级改动，**没有触碰 `src/`、`configs/`、`results/` 里的数据**，CI 的格式 / 静态检查 / 测试门禁每次都跑过且为绿。
3. **当时的判断**：单人值班、改动只涉及文档、且连续修订（三遍核对后又改了两轮），所以按“小改直接落 main”处理——**这个判断不符合规范 p.1，记录在此，不作为先例。**

责任归属：**这 4 条直推由乙（本人）决定并执行，事前未向其他成员说明，也未提出“是否走 Issue + PR”的选项。** 更早的自动化任务说明里也直接写成了“提交后 `git push origin main`”，等于把直推当成了默认路径，没有对照规范 p.1 / §7.3 复核。属流程判断失误，不归因于时间紧或他人。

影响评估：

- 代码与结果未受影响：`src/`、`configs/`、`results/` 无一条直推提交，主矩阵 32 组、α 消融 13 组、误差分析 3 组的产物与哈希都还在 PR #24 那条链路里。
- 可追踪性受损范围：4 条文档提交在 GitHub 上没有对应的 Issue / PR 讨论记录，只能从 commit 本身读。

## 6. 分支清理

| 分支 | 状态 |
| --- | --- |
| `main` | 稳定分支，保留 |
| 12 个 PR 的来源分支 | 合并后均已删除（§7.3 第 ⑦ 步），其中 `fix/results-provenance`、`feat/train-history-logging`、`archive/pre-squash` 于 12-08 批量删除 |
| `jia/rdss-gkhr` | **保留**：该分支在 PR #15 合并后仍有 8 条未合并提交（GKHR 选样实现与 m=250 索引），属他人未完成工作，不代为删除 |

## 7. 补救计划（可执行、有负责人）

| 编号 | 措施 | 负责人 | 状态 |
| --- | --- | --- | --- |
| R1 | 以本文件登记 4 条直推与 #18 缺 Issue 的事实、原因与影响，供验收时直接查阅 | 乙 | **已完成**（本文件即通过 Issue #25 → PR #26 合入，走完整流程） |
| R2 | 此后所有改动（含**丙**的稿件、图表、答辩材料、环境文件）一律：开 Issue → 建短分支 → 提交 → PR 关联 Issue → CI 绿 → squash 合并 → 删分支 | 全组 | 生效中 |
| R3 | 若丙需要补图表脚本或改 `scripts/`，同样走 R2；纯文档修订也不豁免 | 丙 | 待执行 |
| R4 | 最终提交后按 §8.3 打 `v1.0.0` 标签冻结，并确认标签指向的 README 与结果可运行 | 甲 | **已完成**：附注标签 `v1.0.0`（2026-12-31） |
| R5 | 验收前对照 p.18 验收表逐项自查，未满足项在提交说明中列明 | 甲 | 未开始 |

不采取的方案：

- **不改写历史**：`rebase` / `force-push` main 会让已合并 PR 的 commit 失去归属，CI 记录与审查痕迹一并失效，与“团队贡献可追踪”直接冲突。
- **不补造假 Issue**：为 4 条直推倒签 Issue 并声称走过 PR，属于伪造流程证据，比缺口本身更糟。

## 8. 验收自查（对应 p.18 验收表“Git 历史”一行）

| 检查点 | 结论 |
| --- | --- |
| 提交信息符合 `type(scope): summary`，无 “update / final / 提交作业” | 通过（17 条均符合；4 条直推也是 docs/build/chore 前缀） |
| 一次提交只解决一个逻辑问题 | 通过（修订类提交按“核对 → 引用 → 环境”分开） |
| 使用分支与 PR | **部分通过**：13/17 走流程（12 条 PR + 初始建仓），4 条直推见 §5 |
| 团队贡献可追踪 | 通过（Issue 12 个、PR 12 个、`git log` 三者可对齐；缺口已登记） |
| 合并后删分支 | 通过（除 `jia/rdss-gkhr`，理由见 §6） |
| 最终打标签冻结 | 已完成：附注标签 `v1.0.0`，见 §9 |

## 9. 12-08 之后的提交、分支清理与标签冻结（2026-12-31 补记）

### 9.1 经 PR 合并的提交（19 个 PR）

`main` 在 `45e3a44` 之后共新增 23 条提交，其中 20 条来自 20 个 PR（squash 合并、CI 绿）：

| 阶段 | PR | 主题 |
| --- | --- | --- |
| 协作记录（12-08） | #26 | 补协作记录与 4 条直推的补救 |
| 论文与图表（12-08 至 12-28） | #27、#30、#32、#34、#36、#38、#40、#42、#44、#45、#46、#47、#49、#51、#53、#54、#56、#58、#60 | 正文建档、图重绘、拓展实验、α 配对差图、排版与数值校正、附录与 AI 说明 |

累计：远程 32 个 PR 全部 merged；`main` 共 40 条提交。

### 9.2 新增的直推提交（3 条，登记）

| 提交 | 时间 | 作者 | 内容 | 性质 |
| --- | --- | --- | --- | --- |
| `38ee87e` | 12-27 | Deng | `docs(paper): 润色正文表达并降低模板化痕迹` | **直推** |
| `be64749` | 12-31 | pIoneer0104 | `docs(paper): 调整插图宽度并补充生成式 AI 使用说明` | **直推** |
| `8550506` | 12-31 | pIoneer0104 | `docs: 校正分工交接文档中的打分公式与提交清单` | **直推** |

性质与 §5 相同：均为 `docs/`、`paper/sections/` 的文档与版式改动，未触碰 `src/`、`configs/`、`results/`；当时未开 Issue/PR，属流程缺口，按 R1 在此如实登记，不补造假 Issue、不改写历史。此后改动（含本次脱敏与收尾）仍走 PR 或单独说明。

### 9.3 分支清理（2026-12-31）

| 分支 | 处理 | 依据 |
| --- | --- | --- |
| `bing/fix-figures` | 已删除 | PR #32 已合并 |
| `bing/paper` | 已删除 | PR #58 已合并 |
| `bing/paper-wording` | 已删除 | PR #60 已合并 |
| `docs/paper-humanize` | 已删除 | PR #54、#56 已合并 |
| `jia/rdss-gkhr` | 保留 | 合并后仍有 8 条未合并提交（GKHR 选样与 m=250 索引），同 §6 |
| `bing/paper-detemplate-layout` | 保留 | 无 PR 的旧版式草稿，内容已被 #58/#60 覆盖，留待原作者确认后删 |

### 9.4 版本冻结与脱敏

- 附注标签 `v1.0.0` 打在 `main` 收尾提交上（2026-12-31），对应最终论文、图表与结果文件。
- 内网信息脱敏：`requirements-lock.txt`、`docs/nvidia-smi.txt`、`docs/handoff_member_c.md`、`docs/report_plan.md`、`docs/env.md`、`docs/course_deviations.md` 中的内网 IP、端口、`root@`、容器主机名与容器绝对路径改为 `172.26.x.x:<port>`、`<container>`、`<conda-env>` 等占位写法（`docs/env.md` 原本即按此约定）。`results/**/metrics.json` 的 `command` 字段与 `scripts/collect_supplementary_runs.sh` 的容器路径保留为运行证据与脚本默认值，未改动。
