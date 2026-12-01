"""CIFAR-10 读取、划分与选样索引文件管理。

索引文件是选样阶段唯一需要长期保存的产物：体积小、可审查、能证明不同方法
没有偷偷更换未标注池。
"""

from __future__ import annotations

import json
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rdss.utils import get_logger

logger = get_logger(__name__)

# 官方源 cs.toronto.edu 在容器网络不可达，改用实测可用的镜像；
# 下载后按 data/README.md 记录的文件大小与 MD5 校验完整性。
CIFAR10_URL = "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz"
CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR10_DIR = "cifar-10-batches-py"
NUM_TRAIN = 50000
NUM_TEST = 10000


def download_cifar10(data_root: Path) -> Path:
    """下载并解压 CIFAR-10，返回解压后的目录。"""
    target = data_root / CIFAR10_DIR
    if target.is_dir():
        return target

    data_root.mkdir(parents=True, exist_ok=True)
    archive = data_root / CIFAR10_ARCHIVE
    if not archive.exists():
        logger.info("下载 CIFAR-10 到 %s", archive)
        urllib.request.urlretrieve(CIFAR10_URL, archive)
    else:
        logger.info("复用已下载的 CIFAR-10 压缩包 %s", archive)

    with tarfile.open(archive, "r:gz") as tar:
        members = [item for item in tar.getmembers() if CIFAR10_DIR in item.name]
        tar.extractall(data_root, members=members)
    return target


def _load_batch(path: Path) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    return images, labels


def load_cifar10(
    data_root: Path,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.uint8], NDArray[np.int64]]:
    """返回 (训练图像, 训练标签, 测试图像, 测试标签)。"""
    root = download_cifar10(data_root)
    train_images: list[NDArray[np.uint8]] = []
    train_labels: list[NDArray[np.int64]] = []
    for index in range(1, 6):
        images, labels = _load_batch(root / f"data_batch_{index}")
        train_images.append(images)
        train_labels.append(labels)
    test_images, test_labels = _load_batch(root / "test_batch")
    return (
        np.concatenate(train_images, axis=0),
        np.concatenate(train_labels, axis=0),
        test_images,
        test_labels,
    )


def stratified_indices(
    labels: NDArray[np.int64], budget: int, seed: int
) -> NDArray[np.int64]:
    """按类别均匀抽取 budget 个有标注索引（余数分给编号靠前的类）。"""
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got {budget}")
    if budget > labels.size:
        raise ValueError(f"Budget {budget} exceeds pool size {labels.size}")

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class, remainder = divmod(budget, classes.size)
    picked = []
    for position, label in enumerate(classes):
        candidates = np.flatnonzero(labels == label)
        count = per_class + (1 if position < remainder else 0)
        picked.append(rng.choice(candidates, size=count, replace=False))
    return np.sort(np.concatenate(picked)).astype(np.int64)


def save_indices(
    path: Path, indices: NDArray[np.int64], extra: dict | None = None
) -> None:
    """把索引写成 JSON，并记录方法、预算、种子等可追溯信息。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"count": int(indices.size), "indices": [int(i) for i in indices]}
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_indices(path: Path) -> NDArray[np.int64]:
    """读取索引文件并校验数量、非空与唯一性。"""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    indices = np.asarray(payload["indices"], dtype=np.int64)
    if indices.size != int(payload["count"]):
        raise ValueError(
            f"Index count mismatch in {path}: {indices.size} != {payload['count']}"
        )
    if indices.size == 0:
        raise ValueError(f"No indices found in {path}: selection produced nothing")
    if np.unique(indices).size != indices.size:
        raise ValueError(f"Duplicate indices found in {path}")
    if indices.min() < 0:
        raise ValueError(f"Negative index found in {path}")
    return indices
