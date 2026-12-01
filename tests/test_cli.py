"""CLI 入口的回归测试：子命令参数解析与分支执行。"""

from pathlib import Path

from rdss import cli

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fixmatch_base.yaml"


def test_download_data_does_not_require_seed(monkeypatch) -> None:
    """download-data 没有 --seed 参数，main 不应读取 args.seed。"""
    called = []
    monkeypatch.setattr(cli, "_download", lambda config: called.append(config))

    exit_code = cli.main(["download-data", "--config", str(CONFIG)])

    assert exit_code == 0
    assert len(called) == 1
