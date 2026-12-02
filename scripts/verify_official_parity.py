"""与官方 RDSS 实现（``third_party/RDSS``）的选样对拍。

指导书要求“基于其公开代码复现”，因此需要一条可重复执行的证据链，而不是
一句“算法一样”。本脚本做三件事：

1. **核矩阵稀疏度**：把原始 CLIP 特征与 L2 归一化特征分别代入官方的
   ``gaussiankernel``，统计非零比例——这是 D-02（L2 归一化）的依据。
2. **选样逐位对拍**：在真实特征的随机子集上，用官方 ``khsample`` 原文与本仓库
   ``select_rdss`` 跑同一输入、同一预算，比较选出集合是否完全一致。
3. **原始特征行为**：确认官方在未归一化特征下不会“静默退化为取前 m 个”，
   但核矩阵已几乎全为零（纠正早期文档的过强表述）。

官方 ``RDSS.py`` **不修改一行**。它依赖 sklearn / scipy / tqdm，本脚本默认
在 ``sys.modules`` 里注入 numpy 等价实现（``--no-shim`` 则要求真实依赖）。

用法（在仓库根目录、有 ``data/features/*.npy`` 的环境下）::

    python scripts/verify_official_parity.py
    python scripts/verify_official_parity.py --subset 2000 --budget 100
    python scripts/verify_official_parity.py --check-hashes

退出码：0 = 对拍通过；1 = 选出集合不一致或官方实现无法运行。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = REPO_ROOT / "third_party" / "RDSS"
OFFICIAL_PY = OFFICIAL_DIR / "RDSS.py"

# vendored 文件应有的大小（字节），用于发现“复制时被编辑器改过”的情况。
EXPECTED_SIZES = {
    "RDSS.py": 4086,
    "get_cifar_feature.py": 1602,
    "generate_visualization_data.py": 956,
    "visualization.py": 1988,
    "requirements.txt": 306,
    "README.md": 1717,
    "LICENSE": 11558,
}


def _install_shims() -> None:
    """用 numpy 等价实现替换 sklearn / scipy / tqdm。

    官方调用的语义：``pairwise_distances(X, squared=True)`` 与
    ``cdist(A, B, 'sqeuclidean')`` 都是平方欧氏距离，这里逐一照搬同一公式
    （含 ``maximum(·, 0)`` 的数值保护），不改变任何计算结果。
    """

    def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        sa = np.sum(a * a, axis=1)[:, None]
        sb = np.sum(b * b, axis=1)[None, :]
        return np.maximum(sa + sb - 2.0 * (a @ b.T), 0.0)

    sklearn = types.ModuleType("sklearn")
    metrics = types.ModuleType("sklearn.metrics")

    def pairwise_distances(x, squared: bool = True):
        d = _sqdist(x, x)
        return d if squared else np.sqrt(d)

    metrics.pairwise_distances = pairwise_distances
    sklearn.metrics = metrics

    scipy = types.ModuleType("scipy")
    spatial = types.ModuleType("scipy.spatial")
    distance = types.ModuleType("scipy.spatial.distance")

    def cdist(a, b, metric: str = "sqeuclidean"):
        d = _sqdist(a, b)
        d = d if metric == "sqeuclidean" else np.sqrt(d)
        # 官方 khsample 里 `F[j] = ... * kernel(a, b[j:j+1])` 依赖 numpy<2 的
        # 隐式降维：(1, 1) 数组赋给标量在 numpy>=2 会直接抛 ValueError。
        # 这里把 (1, 1) 结果还原成标量，等价于旧版 numpy 的行为，不改变数值。
        if d.shape == (1, 1):
            return float(d[0, 0])
        return d

    distance.cdist = cdist
    spatial.distance = distance
    scipy.spatial = spatial

    tqdm_mod = types.ModuleType("tqdm")

    def tqdm(iterable=None, *args, **kwargs):  # noqa: D103 - 与官方签名兼容
        return iterable

    tqdm_mod.tqdm = tqdm

    sys.modules.setdefault("sklearn", sklearn)
    sys.modules.setdefault("sklearn.metrics", metrics)
    sys.modules.setdefault("scipy", scipy)
    sys.modules.setdefault("scipy.spatial", spatial)
    sys.modules.setdefault("scipy.spatial.distance", distance)
    sys.modules.setdefault("tqdm", tqdm_mod)


def load_official():
    """按文件路径加载官方 ``RDSS.py``，不复制、不重写。"""
    if not OFFICIAL_PY.exists():
        raise SystemExit(f"找不到官方实现：{OFFICIAL_PY}")
    spec = importlib.util.spec_from_file_location("official_rdss", OFFICIAL_PY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def check_hashes() -> int:
    print("=== vendored 文件校验 ===")
    print(f"{'文件':32s} {'字节':>8s} {'期望':>8s}  sha256[:16]")
    ok = True
    for name, expected in EXPECTED_SIZES.items():
        path = OFFICIAL_DIR / name
        if not path.exists():
            print(f"{name:32s} {'缺失':>8s} {expected:8d}  -")
            ok = False
            continue
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()[:16]
        flag = "OK" if len(blob) == expected else "DIFF"
        if len(blob) != expected:
            ok = False
        print(f"{name:32s} {len(blob):8d} {expected:8d}  {digest}  {flag}")
    print()
    return 0 if ok else 1


def kernel_stats(features: np.ndarray, label: str) -> tuple[float, float]:
    """返回（距离²中位数, 核值非零比例）。距离按官方公式计算。"""
    n = features.shape[0]
    sq = (
        np.sum(features * features, axis=1)[:, None]
        + np.sum(features * features, axis=1)[None, :]
        - 2.0 * (features @ features.T)
    )
    sq = np.maximum(sq, 0.0)
    kernel = np.exp(-0.5 * sq)
    median = float(np.median(sq))
    nonzero = float(np.mean(kernel > 0.0))
    print(
        f"  {label:12s} n={n:5d}  范数={np.linalg.norm(features, axis=1).mean():7.4f}  "
        f"距离²中位数={median:9.4f}  核值非零={nonzero:6.2%}"
    )
    return median, nonzero


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--features",
        type=Path,
        default=REPO_ROOT / "data" / "features" / "cifar10_clip_vit_b32.npy",
        help="原始 CLIP 特征（未归一化）",
    )
    parser.add_argument("--subset", type=int, default=5000, help="随机子集大小")
    parser.add_argument("--budget", type=int, default=250, help="选样预算 m")
    parser.add_argument("--seed", type=int, default=0, help="子集抽样种子")
    parser.add_argument(
        "--no-shim",
        action="store_true",
        help="不注入 numpy 替身，要求环境已装 scikit-learn / scipy / tqdm",
    )
    parser.add_argument(
        "--check-hashes", action="store_true", help="只校验 vendored 文件，不做对拍"
    )
    args = parser.parse_args(argv)

    if args.check_hashes:
        return check_hashes()

    if not args.features.exists():
        raise SystemExit(
            f"找不到特征文件：{args.features}\n"
            "请在容器 / 已抽取特征的机器上运行，或显式传 --features。"
        )

    if not args.no_shim:
        _install_shims()

    official = load_official()
    from rdss.features import l2_normalize
    from rdss.selectors import select_rdss

    raw = np.load(args.features).astype(np.float32)
    if raw.ndim != 2:
        raise SystemExit(f"特征维度异常：{raw.shape}")
    rng = np.random.default_rng(args.seed)
    subset = np.sort(rng.choice(raw.shape[0], size=args.subset, replace=False))
    raw_sub = np.ascontiguousarray(raw[subset], dtype=np.float32)
    l2_sub = np.ascontiguousarray(l2_normalize(raw_sub), dtype=np.float32)

    print("=== 1. 核矩阵稀疏度（官方 gaussiankernel，γ=0.5）===")
    _, nz_raw = kernel_stats(raw_sub, "原始")
    _, nz_l2 = kernel_stats(l2_sub, "L2 归一化")
    print(
        f"  → 原始特征下 {(1 - nz_raw):.1%} 的核值下溢为 0；L2 下非零比例 {nz_l2:.1%}"
    )
    print()

    budget = args.budget
    alpha = 1.0 - 1.0 / np.sqrt(budget)

    print(f"=== 2. 选样逐位对拍（子集 {args.subset}，m={budget}，α={alpha:.6f}）===")
    t0 = time.time()
    picked_off, _ = official.khsample(
        l2_sub.copy(), official.gaussiankernel, n=budget, alpha=alpha
    )
    t_off = time.time() - t0
    t0 = time.time()
    picked_ours = select_rdss(l2_sub, budget=budget, gamma=0.5)
    t_our = time.time() - t0

    off_sorted = np.sort(np.asarray(picked_off, dtype=np.int64))
    same = bool(np.array_equal(off_sorted, picked_ours))
    overlap = int(np.intersect1d(off_sorted, picked_ours).size)
    print(f"  官方 khsample   {t_off:6.1f}s   我们 select_rdss {t_our:6.1f}s")
    print(f"  集合完全一致：{same}    重合：{overlap}/{budget}")
    print(f"  官方前 8：{off_sorted[:8].tolist()}")
    print(f"  我们前 8：{picked_ours[:8].tolist()}")
    print()

    print("=== 3. 官方在未归一化特征下的行为 ===")
    picked_raw, _ = official.khsample(
        raw_sub.copy(), official.gaussiankernel, n=budget, alpha=alpha
    )
    raw_sorted = np.sort(np.asarray(picked_raw, dtype=np.int64))
    degenerate = bool(np.array_equal(raw_sorted, np.arange(budget)))
    print(f"  是否退化为 0..{budget - 1}：{degenerate}")
    print(f"  与 L2 版本重合：{np.intersect1d(raw_sorted, off_sorted).size}/{budget}")
    print(f"  前 8：{raw_sorted[:8].tolist()}")
    if degenerate:
        print(
            f"  → 核值仅 {nz_raw:.2%} 非零，argmin 在大量并列的 0 上取最小下标，"
            "选样退化为顺序取前 m 个"
        )
    else:
        print(
            f"  → 未完全退化（核值 {nz_raw:.2%} 非零仍能打破并列），"
            "但代表性项已近似失效"
        )
    print("  该段只作偏离说明，不计入对拍结论")
    print()

    verdict = "PASS" if same else "FAIL"
    print(f"=== 对拍结论：{verdict}（判据：选出集合与官方逐位一致）===")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT / "src"))
    raise SystemExit(main())
