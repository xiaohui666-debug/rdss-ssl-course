# 来源与修改记录

本目录是官方实现的**原样副本**，用于满足“基于公开代码复现”的可核查要求，
并作为 `scripts/verify_official_parity.py` 的对拍对象。

| 项目 | 内容 |
|---|---|
| 上游仓库 | https://github.com/YanhuiAILab/RDSS |
| 锁定 commit | `3d7bbd651ac497303c5b569f7c2e2e672841978c`（2024-10-09） |
| 许可证 | Apache-2.0，见同目录 `LICENSE`（未修改，未移除任何声明） |
| 引入方式 | 手动复制（容器无法访问 github.com，且课程要求单一 commit 可追溯，故不用 submodule） |
| 修改内容 | **无**。7 个文件与上游逐字节一致，sha256 见下表 |

## 文件校验

与上游同 commit 的副本逐字节一致（sha256 全值）：

| 文件 | 字节 | sha256 |
|---|---|---|
| `RDSS.py` | 4086 | `5e4d93876ba91897d9830fdb239e70c0ef9ce31ee00c906a15782eadefe9b552` |
| `get_cifar_feature.py` | 1602 | `ab5fb758acde603c7dce9098e282420e15afca0d7bce51e35f725a79b9fabb44` |
| `generate_visualization_data.py` | 956 | `aa2ba299e6116596b803956f8d52cb922dc0a3495b2cef866ad021f13df2018e` |
| `visualization.py` | 1988 | `2ea50bfb5d131ecacc4b77c4324224c15781ceee915b4a0a92ee32ae8cec2026` |
| `README.md` | 1717 | `4dca6092720f220ef6c6818984a070e316f72b4f3f121f0e02efd1aa8b0c873d` |
| `requirements.txt` | 306 | `86a47ee49cca9f54a1e06628130636648eb36006f243a6204dd4e51b1b01ae84` |
| `LICENSE` | 11558 | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` |

重新校验：`python scripts/verify_official_parity.py --check-hashes`

## 上游仓库的已知问题（不修改，仅记录）

1. **`get_cifar_feature.py:14` 随机初始化**：`CLIPVisionModel(config)` 未加载
   预训练权重，输出近似常量（实测 8 张随机输入范数全为 27.713、距离²中位数
   14.95）。按字面运行，选样结果接近随机。本仓库改用 `from_pretrained`，
   记为偏离 D-05。
2. **`gaussiankernel` 直接把未归一化特征代入 `exp(-0.5 * d²)`**：50000 样本下
   97.3% 的核值下溢为 0（实测非零比例 2.66%）。本仓库先做 L2 归一化，
   记为偏离 D-02。
3. **仓库不含训练器**：只有 `RDSS.py`（选样）、`get_cifar_feature.py`（特征）、
   `visualization.py`（可视化）等 5 个脚本，FixMatch 训练器需自行实现——
   指导书亦只要求“运行官方 RDSS/GKHR”，故训练器为本仓库自研，见 D-08~D-14。
4. **`khsample` 返回选择顺序而非排序索引**：本仓库返回排序后的索引，集合等价、
   顺序不同，记为 D-04 的一部分。
5. **与 numpy>=2 不兼容**：`RDSS.py:34` 的
   `F[j] = ... * kernel(a, b[j:j+1])` 把 `(1, 1)` 数组赋给标量，依赖 numpy<2 的
   隐式降维，在 numpy 2.x 下抛 `ValueError: setting an array element with a
   sequence`。对拍脚本在依赖替身里把 `(1, 1)` 结果还原为标量（与旧版行为
   等价、数值不变），因此本目录代码仍保持逐字节原样；若要用真实 sklearn/scipy
   跑官方脚本，需 `pip install "numpy<2"`。

## 依赖替身说明（不改上游代码）

官方 `RDSS.py` 依赖 `sklearn.metrics.pairwise_distances`、`scipy.spatial.distance.cdist`
与 `tqdm`。对拍脚本在 `sys.path` 前置一层 numpy 等价实现（`--shim`，默认开启），
公式与官方调用完全相同（平方欧氏距离），**不修改 `RDSS.py` 任何一行**。
关闭替身时脚本会要求环境已装 scikit-learn / scipy。
