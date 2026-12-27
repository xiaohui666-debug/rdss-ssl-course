"""冒烟测试：小模型前向与反向，不依赖完整数据与长时间训练。"""

import numpy as np
import pytest


def test_small_cnn_forward_and_backward() -> None:
    torch = pytest.importorskip("torch")
    from rdss.fixmatch import SmallCNN

    model = SmallCNN(num_classes=10, width=8)
    inputs = torch.randn(2, 3, 32, 32)
    logits = model(inputs)

    assert logits.shape == (2, 10)
    loss = logits.sum()
    loss.backward()
    assert model.classifier.weight.grad is not None


def test_collect_predictions_keeps_order_and_dtype() -> None:
    """逐样本预测按 loader 顺序返回，并与真实标签一一对应。"""
    torch = pytest.importorskip("torch")
    from rdss.fixmatch import _collect_predictions

    class ThresholdModel(torch.nn.Module):
        """均值大于 0 判为第 1 类，否则判为第 0 类。"""

        def forward(self, inputs):
            score = inputs.mean(dim=(1, 2, 3))
            return torch.stack([-score, score], dim=1)

    features = torch.tensor(
        [
            [[[1.0, 1.0], [1.0, 1.0]]] * 3,
            [[[-1.0, -1.0], [-1.0, -1.0]]] * 3,
            [[[1.0, 1.0], [1.0, 1.0]]] * 3,
            [[[-1.0, -1.0], [-1.0, -1.0]]] * 3,
        ]
    )
    labels = torch.tensor([1, 0, 1, 0])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(features, labels), batch_size=2
    )

    predicted, expected = _collect_predictions(
        ThresholdModel(), loader, torch.device("cpu")
    )

    assert predicted.dtype == np.int64
    assert predicted.tolist() == [1, 0, 1, 0]
    assert expected.tolist() == [1, 0, 1, 0]


def test_clip_transform_matches_official_input_shape() -> None:
    """官方预处理只有 Resize(224) + ToTensor，不裁剪也不归一化。"""
    pytest.importorskip("torchvision")
    image_module = pytest.importorskip("PIL.Image")
    from rdss.features import build_clip_transform

    image = image_module.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    tensor = build_clip_transform()(image)

    assert tuple(tensor.shape) == (3, 224, 224)
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0
