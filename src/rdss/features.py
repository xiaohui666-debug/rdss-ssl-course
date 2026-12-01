"""冻结特征抽取：CIFAR-10 图像 -> ResNet-18 全局池化特征。

选样方法的公平比较依赖“所有方法使用同一个冻结特征抽取器”，因此这里把
权重来源、输入尺寸和输出形状写进元数据，随特征文件一起保存。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def extract_features(
    images: NDArray[np.uint8],
    batch_size: int = 256,
    device: str = "cuda",
) -> NDArray[np.float32]:
    """用 ImageNet 预训练 ResNet-18 抽取特征，返回 (n, 512)。

    特征抽取阶段必须关闭梯度并使用 eval 模式，保证不同方法的输入特征完全
    一致。
    """
    import torch
    from torchvision import models

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    outputs = []

    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size]
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
            tensor = (tensor - mean) / std
            outputs.append(model(tensor.to(device)).cpu())

    return torch.cat(outputs, dim=0).numpy().astype(np.float32)


def save_features(
    path: Path,
    features: NDArray[np.float32],
    source: str = "torchvision resnet18 IMAGENET1K_V1",
) -> None:
    """保存特征矩阵，并写入可追溯的元数据 sidecar。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, features)
    metadata = {
        "source": source,
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
