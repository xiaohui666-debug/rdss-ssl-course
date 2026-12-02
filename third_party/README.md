# 第三方代码

## `RDSS/`：官方实现（原样副本）

| 项目 | 内容 |
|---|---|
| 上游 | https://github.com/YanhuiAILab/RDSS |
| commit | `3d7bbd651ac497303c5b569f7c2e2e672841978c` |
| 许可证 | Apache-2.0（`RDSS/LICENSE`，未修改，11358 字节） |
| 修改 | **无**，7 个文件逐字节一致，sha256 见 `RDSS/VENDOR.md` |

引入目的：指导书要求“基于其公开代码复现”，需要有可核查的上游副本与对拍对象。
选用手动 vendor 而非 submodule，原因是训练容器无法访问 github.com，且课程要求
单一 commit 可追溯，submodule 在浅克隆下容易失效。

`src/rdss/selectors.py` 不复制官方代码，而是按官方算法分块重写（官方实现会一次性
构造 `(N, N)` 核矩阵，50000 样本约 20 GB，容器内存不足），与官方的一致性由
对拍脚本保证。

## 对拍

```bash
python scripts/verify_official_parity.py                  # 5000 子集，m=250
python scripts/verify_official_parity.py --subset 2000 --budget 100
python scripts/verify_official_parity.py --check-hashes    # 只校验副本完整性
```

脚本做三件事：

1. 统计官方 `gaussiankernel` 在原始 / L2 归一化特征下的核值非零比例（D-02 的依据）；
2. 用官方 `khsample` 原文与 `select_rdss` 跑同一输入，比较选出集合是否逐位一致；
3. 确认官方在未归一化特征下“不会静默退化为取前 m 个”，但核矩阵 97% 以上为零。

官方 `RDSS.py` 依赖 sklearn / scipy / tqdm，脚本默认注入 numpy 等价实现
（平方欧氏距离，公式相同），**不修改官方任何一行**；`--no-shim` 可关闭替身。

最近一次在容器内的结果（真实 CLIP 特征，5000 子集，m=250）：

```
官方 khsample 37.2s / 我们 select_rdss 44.7s
集合完全一致：True    重合 250/250
前 6 个  官方=[6, 11, 23, 52, 70, 90]
          我们=[6, 11, 23, 52, 70, 90]
```

## 训练器

官方仓库只有 5 个脚本（选样、特征抽取、可视化），**不含 FixMatch 训练器**；
指导书亦只要求“运行官方 RDSS/GKHR”，故训练器为本仓库自研，配方偏离逐条记在
`docs/course_deviations.md`（D-08~D-14）。

## 生成索引

RDSS 索引由本仓库生成，无需运行官方脚本：

```bash
python -m rdss.cli select --config configs/rdss_m250.yaml --seed 0
```

输出写入 `results/indices/rdss_m250_seed<种子>.json`。算法与官方 `khsample`
的一致性由 `scripts/verify_official_parity.py` 在真实特征子集上做逐位对拍
（250/250），小规模逻辑另由
`tests/test_selectors.py::test_rdss_matches_official_khsample_logic` 覆盖。
