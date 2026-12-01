"""冒烟测试：小模型前向与反向，不依赖完整数据与长时间训练。"""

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
