"""标签知情上界选择器（仅分析用）。

与 ``selectors.py`` 的三条规则不同，这里的选择**读取真实标签**：在每个类别内
均匀抽样，使类分布完全均衡（类分布 TV 恒为 0）。它不代表任何可用方法，
只用来回答"类别均衡最多能把准确率推到多高"，因此单独成模块，不与
``selectors.py`` 混在一起——后者用函数签名拿不到标签来保证不泄漏。

任何写进论文的结果都必须注明"仅分析用，选择阶段读取标签"。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def select_uniform_by_class(
    labels: NDArray[np.int64],
    budget: int,
    num_classes: int,
    seed: int = 0,
) -> NDArray[np.int64]:
    """每个类别随机抽取 ``budget // num_classes`` 个样本。

    预算必须能被类别数整除（m=250/10 与 m=40/10 都整除）；不整除直接报错，
    不做"余数塞给前几个类"的近似，免得读表时说不清每类到底几张。
    """
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got {budget}")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    if budget % num_classes != 0:
        raise ValueError(
            f"Budget {budget} is not divisible by num_classes {num_classes}"
        )
    per_class = budget // num_classes
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for cls in range(num_classes):
        members = np.flatnonzero(labels == cls)
        if members.size < per_class:
            raise ValueError(
                f"Class {cls} has {members.size} samples, needs {per_class}"
            )
        picked.append(rng.choice(members, size=per_class, replace=False))
    return np.sort(np.concatenate(picked).astype(np.int64))
