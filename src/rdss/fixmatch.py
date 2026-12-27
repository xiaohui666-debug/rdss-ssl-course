"""FixMatch 训练器（课程规模，CIFAR-10 32x32）。

与论文的差异必须显式记录：
- 主干是可从小样本跑通的小型 CNN，而非 Wide ResNet-28-8；
- 每个有标注 batch 只配一个无标注 batch（论文为 mu=7）；
- 训练按总步数计，步数按课程算力缩减。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from rdss.config import TrainConfig
from rdss.metrics import accuracy, confusion_matrix, macro_f1, per_class_recall

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LabeledCifar(Dataset):
    """只暴露被选中的有标注样本。"""

    def __init__(
        self,
        images: NDArray[np.uint8],
        labels: NDArray[np.int64],
        indices: NDArray[np.int64],
        transform: transforms.Compose,
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        index = int(self.indices[position])
        return self.transform(self.images[index]), int(self.labels[index])


class UnlabeledCifar(Dataset):
    """同时返回弱增强与强增强视图，标签不暴露给训练器。"""

    def __init__(
        self,
        images: NDArray[np.uint8],
        indices: NDArray[np.int64],
        weak: transforms.Compose,
        strong: transforms.Compose,
    ) -> None:
        self.images = images
        self.indices = indices
        self.weak = weak
        self.strong = strong

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(
        self, position: int
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], int]:
        image = self.images[int(self.indices[position])]
        return (self.weak(image), self.strong(image)), 0


class SmallCNN(nn.Module):
    """课程规模的分类主干，3 个卷积阶段 + 全局池化。"""

    def __init__(self, num_classes: int = 10, width: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, width),
            _conv_block(width, width * 2),
            _conv_block(width * 2, width * 4),
        )
        self.classifier = nn.Linear(width * 4, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        pooled = functional.adaptive_avg_pool2d(features, 1).flatten(1)
        return self.classifier(pooled)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _build_transforms() -> tuple[
    transforms.Compose, transforms.Compose, transforms.Compose
]:
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    weak = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    strong = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=10),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluate = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return weak, strong, evaluate


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 的随机种子，并关闭 cuDNN 的非确定性算法。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init(worker_id: int) -> None:
    """让每个 DataLoader worker 的增强随机性也由主种子派生，保证可复现。

    多进程下各 worker 有独立的 Python 随机状态，不显式设置会让强增强
    （RandAugment）的结果在两次运行间不同。
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """逐样本收集预测类别与真实类别，保持测试集原始顺序。"""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            logits = model(inputs.to(device))
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(batch_targets.cpu())
    predicted = torch.cat(predictions).numpy().astype(np.int64)
    expected = torch.cat(targets).numpy().astype(np.int64)
    return predicted, expected


def evaluate_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    """在给定数据集上计算测试准确率与宏平均 F1。"""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            logits = model(inputs.to(device))
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(batch_targets.cpu())
    predicted = torch.cat(predictions).numpy()
    expected = torch.cat(targets).numpy()
    return {
        "test_accuracy": accuracy(expected, predicted),
        "macro_f1": macro_f1(expected, predicted, num_classes),
    }


def evaluate_detailed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    """在给定数据集上计算准确率、宏 F1、混淆矩阵与每类召回率。

    只用于最终评估（``--detailed-eval``），训练过程中的周期评估仍走
    :func:`evaluate_metrics`，避免把 10x10 混淆矩阵写进每个 history 点。
    """
    model.eval()
    predicted, expected = _collect_predictions(model, loader, device)
    return {
        "test_accuracy": accuracy(expected, predicted),
        "macro_f1": macro_f1(expected, predicted, num_classes),
        "confusion_matrix": confusion_matrix(expected, predicted, num_classes),
        "per_class_recall": per_class_recall(expected, predicted, num_classes),
        "per_class_support": np.bincount(expected, minlength=num_classes)
        .astype(int)
        .tolist(),
    }


def run_fixmatch(
    images: NDArray[np.uint8],
    labels: NDArray[np.int64],
    labeled_indices: NDArray[np.int64],
    unlabeled_indices: NDArray[np.int64],
    test_images: NDArray[np.uint8],
    test_labels: NDArray[np.int64],
    config: TrainConfig,
    seed: int,
    device_name: str = "cuda",
    num_classes: int = 10,
    save_model_path: Path | None = None,
    save_preds_path: Path | None = None,
    detailed_eval: bool = False,
) -> dict[str, Any]:
    """训练 FixMatch 并返回测试集指标。

    训练过程中每隔 ``config.eval_interval`` 步记录一次测试准确率、训练损失、
    伪标签平均置信度与覆盖率（mask 比例），写入返回值的 ``history``。
    伪标签的**真实准确率**只能在训练结束后用标签复核，故单独在最后计算一次
    ``pseudo_label_accuracy``，不参与训练过程。

    ``final_eval`` 与 ``model_path`` 只在开启 ``detailed_eval`` /
    ``save_model_path`` 时出现，用于模型端误差分析；``predictions_path`` 只在
    开启 ``save_preds_path`` 时出现，把测试集逐样本预测写成 ``.npy``。默认全部
    关闭，主矩阵的 ``metrics.json`` 结构与既有结果保持逐字段一致。

    ``peak_memory_mb`` 在 GPU 上恒为必填字段，取整个训练过程的
    ``torch.cuda.max_memory_allocated`` 峰值；CPU 运行下不写该字段。
    """
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed_everything(seed)

    weak, strong, evaluate_transform = _build_transforms()
    labeled_dataset = LabeledCifar(images, labels, labeled_indices, weak)
    unlabeled_dataset = UnlabeledCifar(images, unlabeled_indices, weak, strong)
    test_dataset = LabeledCifar(
        test_images,
        test_labels,
        np.arange(test_labels.size, dtype=np.int64),
        evaluate_transform,
    )

    pin_memory = device.type == "cuda"
    worker_count = max(0, int(config.num_workers))
    if len(unlabeled_dataset) < config.batch_size * config.mu:
        raise ValueError(
            f"Unlabeled pool ({len(unlabeled_dataset)}) is smaller than "
            f"batch_size*mu ({config.batch_size * config.mu})"
        )

    labeled_generator = torch.Generator().manual_seed(seed)
    unlabeled_generator = torch.Generator().manual_seed(seed + 1)
    test_generator = torch.Generator().manual_seed(seed + 2)

    labeled_loader = DataLoader(
        labeled_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=worker_count,
        drop_last=True,
        pin_memory=pin_memory,
        generator=labeled_generator,
        worker_init_fn=_worker_init,
        persistent_workers=worker_count > 0,
    )
    # FixMatch 的无标注 batch 为 batch_size * mu；mu=1 时与原实现等价。
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=config.batch_size * config.mu,
        shuffle=True,
        num_workers=worker_count,
        drop_last=True,
        pin_memory=pin_memory,
        generator=unlabeled_generator,
        worker_init_fn=_worker_init,
        persistent_workers=worker_count > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=worker_count,
        pin_memory=pin_memory,
        generator=test_generator,
        worker_init_fn=_worker_init,
        persistent_workers=worker_count > 0,
    )

    model = SmallCNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=0.9,
        weight_decay=config.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.steps
    )

    model.train()
    labeled_iterator = iter(labeled_loader)
    unlabeled_iterator = iter(unlabeled_loader)
    history: list[dict[str, float | int]] = []
    loss_accumulator = torch.zeros((), device=device)
    confidence_accumulator = torch.zeros((), device=device)
    masked_accumulator = torch.zeros((), device=device)
    accumulated_steps = 0
    accumulated_samples = 0
    for step in range(config.steps):
        try:
            inputs, targets = next(labeled_iterator)
        except StopIteration:
            labeled_iterator = iter(labeled_loader)
            inputs, targets = next(labeled_iterator)
        try:
            (weak_images, strong_images), _ = next(unlabeled_iterator)
        except StopIteration:
            unlabeled_iterator = iter(unlabeled_loader)
            (weak_images, strong_images), _ = next(unlabeled_iterator)

        inputs = inputs.to(device)
        targets = targets.to(device)
        weak_images = weak_images.to(device)
        strong_images = strong_images.to(device)

        supervised = functional.cross_entropy(model(inputs), targets)
        with torch.no_grad():
            probabilities = torch.softmax(model(weak_images), dim=1)
            confidence, pseudo_labels = probabilities.max(dim=1)
            mask = (confidence >= config.tau).float()
        unsupervised = functional.cross_entropy(
            model(strong_images), pseudo_labels, reduction="none"
        )
        loss = supervised + config.lambda_u * (unsupervised * mask).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_accumulator += loss.detach()
        confidence_accumulator += confidence.sum()
        masked_accumulator += mask.sum()
        accumulated_steps += 1
        accumulated_samples += int(confidence.numel())

        steps_done = step + 1
        if steps_done % config.eval_interval == 0 or steps_done == config.steps:
            snapshot = evaluate_metrics(model, test_loader, device, num_classes)
            history.append(
                {
                    "step": steps_done,
                    "test_accuracy": snapshot["test_accuracy"],
                    "macro_f1": snapshot["macro_f1"],
                    "train_loss": float(loss_accumulator.item()) / accumulated_steps,
                    "mask_ratio": float(masked_accumulator.item())
                    / accumulated_samples,
                    "mean_confidence": float(confidence_accumulator.item())
                    / accumulated_samples,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )
            print(
                f"[{steps_done}/{config.steps}] "
                f"acc={snapshot['test_accuracy']:.4f} "
                f"f1={snapshot['macro_f1']:.4f} "
                f"loss={history[-1]['train_loss']:.4f} "
                f"mask={history[-1]['mask_ratio']:.3f} "
                f"conf={history[-1]['mean_confidence']:.4f}",
                flush=True,
            )
            model.train()
            loss_accumulator = torch.zeros((), device=device)
            confidence_accumulator = torch.zeros((), device=device)
            masked_accumulator = torch.zeros((), device=device)
            accumulated_steps = 0
            accumulated_samples = 0

    # 伪标签真实准确率：训练结束后的诊断，不参与优化，标签只在此处使用。
    # 使用确定性变换，与训练中 weak 增强得到的伪标签存在轻微差异，仅作参考。
    pool_dataset = LabeledCifar(images, labels, unlabeled_indices, evaluate_transform)
    pool_loader = DataLoader(pool_dataset, batch_size=512, shuffle=False)
    pseudo_label_metrics = evaluate_metrics(model, pool_loader, device, num_classes)

    extras: dict[str, Any] = {}
    if detailed_eval:
        detailed = evaluate_detailed(model, test_loader, device, num_classes)
        final_accuracy = detailed["test_accuracy"]
        final_f1 = detailed["macro_f1"]
        extras["final_eval"] = {
            "confusion_matrix": detailed["confusion_matrix"],
            "per_class_recall": detailed["per_class_recall"],
            "per_class_support": detailed["per_class_support"],
        }
    elif history and history[-1]["step"] == config.steps:
        final_accuracy = float(history[-1]["test_accuracy"])
        final_f1 = float(history[-1]["macro_f1"])
    else:
        final = evaluate_metrics(model, test_loader, device, num_classes)
        final_accuracy = final["test_accuracy"]
        final_f1 = final["macro_f1"]

    if save_model_path is not None:
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_model_path)
        extras["model_path"] = str(save_model_path)

    if save_preds_path is not None:
        predicted, expected = _collect_predictions(model, test_loader, device)
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_preds_path, predicted)
        np.save(save_preds_path.with_name("test_labels.npy"), expected)
        extras["predictions_path"] = str(save_preds_path)

    if device.type == "cuda":
        extras["peak_memory_mb"] = round(
            torch.cuda.max_memory_allocated(device) / 2**20, 1
        )

    return {
        "test_accuracy": final_accuracy,
        "macro_f1": final_f1,
        "pseudo_label_accuracy": pseudo_label_metrics["test_accuracy"],
        "history": history,
        **extras,
    }
