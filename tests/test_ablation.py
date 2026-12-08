"""α 消融：配置校验与索引路径必须与默认 α 分离。"""

from pathlib import Path

import pytest

from rdss.cli import _indices_path
from rdss.config import ExperimentConfig, SelectionConfig, TrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE = """
name: t
seed_select: 0
seed_train: 0
num_classes: 10
selection:
  method: {method}
  budget: 250
  features: f.npy
{extra}
"""


def _write(tmp_path: Path, method: str, extra: str = "") -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(BASE.format(method=method, extra=extra).lstrip(), encoding="utf-8")
    return path


def test_default_alpha_is_none() -> None:
    assert SelectionConfig().alpha is None


def test_alpha_is_rejected_for_non_rdss_methods(tmp_path) -> None:
    path = _write(tmp_path, "random", "  alpha: 0.5\n")

    with pytest.raises(ValueError, match="alpha 只对 method=rdss 生效"):
        load_config(path)


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_alpha_out_of_range_is_rejected(tmp_path, alpha: float) -> None:
    path = _write(tmp_path, "rdss", f"  alpha: {alpha}\n")

    with pytest.raises(ValueError, match="selection.alpha 必须落在"):
        load_config(path)


def test_alpha_index_path_does_not_collide_with_default() -> None:
    def build(alpha: float | None) -> ExperimentConfig:
        return ExperimentConfig(
            name="t",
            data_root=Path("data/raw"),
            seed_select=0,
            seed_train=0,
            num_classes=10,
            selection=SelectionConfig(method="rdss", budget=250, alpha=alpha),
            train=TrainConfig(),
        )

    default = _indices_path(build(None), 0)
    boundary = _indices_path(build(1.0), 0)
    fractional = _indices_path(build(0.9), 0)

    assert default.name == "rdss_m250_seed0.json"
    assert boundary.name == "rdss_m250_seed0_a1.json"
    assert fractional.name == "rdss_m250_seed0_a0p9.json"
    assert len({default, boundary, fractional}) == 3


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_ablation_configs_load_with_expected_alpha(alpha: float) -> None:
    name = f"ablate_alpha{int(alpha)}_m250.yaml"
    config = load_config(REPO_ROOT / "configs" / name)

    assert config.selection.alpha == alpha
    assert config.selection.method == "rdss"
    assert config.selection.budget == 250
    assert config.train.steps == 262144
    assert config.train.mu == 1
