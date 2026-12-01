"""冻结特征抽取：CIFAR-10 图像 -> CLIP ViT-B/32 池化特征。

与官方 RDSS 仓库的 ``get_cifar_feature.py`` 保持一致：

- 模型：``transformers.CLIPVisionModel``，权重目录 ``clip-vit-base-patch32``；
- 预处理：``Resize((224, 224))`` + ``ToTensor()``，官方未做 CLIP 均值方差归一化，
  本仓库同样不做；
- 输出：``model(images).pooler_output``，维度 768；
- 只处理 CIFAR-10 官方训练集 50000 张，测试集不参与特征抽取。

官方脚本用 ``CLIPVisionModel(config)`` 随机初始化后再前向，这里改用
``CLIPVisionModel.from_pretrained`` 加载真实预训练权重；除此之外输入尺寸、
变换、特征层与输出形状完全一致。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rdss.utils import get_logger

CLIP_IMAGE_SIZE = 224
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

logger = get_logger(__name__)


def build_clip_transform():
    """官方预处理：直接 Resize 到 224，不做中心裁剪与归一化。"""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)),
            transforms.ToTensor(),
        ]
    )


def extract_features(
    images: NDArray[np.uint8],
    batch_size: int = 256,
    device: str = "cuda",
    model_dir: str | Path = "clip-vit-base-patch32",
) -> NDArray[np.float32]:
    """用 CLIP ViT-B/32 抽取特征，返回 (n, 768) float32。

    特征抽取阶段关闭梯度并使用 eval 模式，保证所有选样方法拿到完全相同的
    输入特征。
    """
    import torch
    from torchvision import transforms
    from transformers import CLIPVisionModel

    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA 不可用，特征抽取回退到 CPU")
        device = "cpu"
    logger.info(
        "抽取 CLIP 特征: samples=%d batch_size=%d device=%s model_dir=%s",
        images.shape[0],
        batch_size,
        device,
        model_dir,
    )
    model = CLIPVisionModel.from_pretrained(str(model_dir))
    model = model.to(device).eval()

    transform = build_clip_transform()
    to_pil = transforms.ToPILImage()
    outputs = []

    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size]
            tensor = torch.stack([transform(to_pil(image)) for image in batch])
            features = model(tensor.to(device)).pooler_output
            outputs.append(features.cpu())

    return torch.cat(outputs, dim=0).numpy().astype(np.float32)


def l2_normalize(features: NDArray[np.float32]) -> NDArray[np.float32]:
    """按行做 L2 归一化，返回同形状 float32 矩阵。

    RDSS 的 GKHR 使用高斯核 ``exp(-gamma * ||a - b||^2)``，未归一化的
    768 维特征会让距离平方达到数千量级，核值下溢为 0；先归一化可避免退化。
    """
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
    return (features / norms).astype(np.float32, copy=False)


def save_features(
    path: Path,
    features: NDArray[np.float32],
    source: str = "transformers CLIPVisionModel clip-vit-base-patch32 pooler_output",
    model_dir: str | Path = "clip-vit-base-patch32",
    l2_normalized: bool = False,
) -> None:
    """保存特征矩阵，并写入可追溯的元数据 sidecar。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, features)
    metadata = {
        "source": source,
        "model_id": CLIP_MODEL_ID,
        "model_dir": str(model_dir),
        "image_size": CLIP_IMAGE_SIZE,
        "pooling": "pooler_output",
        "transform": ["Resize((224, 224))", "ToTensor()"],
        "l2_normalized": l2_normalized,
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "特征已保存: shape=%s dtype=%s -> %s", features.shape, features.dtype, path
    )
