"""汇总 results_exp 下的拓展实验结果（仅分析上界与 m=40 高难档）。

主矩阵汇总仍走 ``scripts/summarize.py``（它只扫 ``results/runs``）。本脚本只扫
``results_exp/<tag>/runs/*/metrics.json``，产物写到
``results_exp/summary_ext.{csv,md}``，不触碰主表与 ``results/summary.csv``。

用法（在仓库根目录）::

    python scripts/summarize_ext.py
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "results_exp"


def collect() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(EXP_DIR.glob("*/runs/*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiment = str(payload["experiment"])
        expected = (
            f"{experiment}_sel{payload['seed_select']}_trn{payload.get('seed_train')}"
        )
        if path.parent.name != expected:
            print(f"skip {path.parent.name}: 目录名与 experiment 字段不一致")
            continue
        metrics = payload["metrics"]
        rows.append(
            {
                "experiment": experiment,
                "seed_select": payload["seed_select"],
                "seed_train": payload.get("seed_train"),
                "method": payload["selection"]["method"],
                "budget": payload["selection"]["budget"],
                "test_accuracy": metrics["test_accuracy"],
                "macro_f1": metrics.get("macro_f1"),
                "selection_seconds": metrics.get("selection_seconds"),
                "git_commit": payload.get("git_commit", "unknown"),
            }
        )
    return rows


def _mean_std(values: list[object]) -> tuple[float | None, float | None]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None, None
    spread = statistics.stdev(present) if len(present) > 1 else 0.0
    return statistics.mean(present), spread


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["experiment"])].append(row)

    summary = []
    for name, items in sorted(grouped.items()):
        accuracy_mean, accuracy_std = _mean_std(
            [item["test_accuracy"] for item in items]
        )
        f1_mean, f1_std = _mean_std([item["macro_f1"] for item in items])
        selection_mean, _ = _mean_std([item["selection_seconds"] for item in items])
        summary.append(
            {
                "experiment": name,
                "seeds": len(items),
                "mean_accuracy": accuracy_mean,
                "std_accuracy": accuracy_std,
                "mean_macro_f1": f1_mean,
                "std_macro_f1": f1_std,
                "mean_selection_seconds": selection_mean,
            }
        )
    return summary


def _format_mean_std(mean: object, spread: object, digits: int = 4) -> str:
    if mean is None:
        return "—"
    return f"{float(mean):.{digits}f} ± {float(spread):.{digits}f}"


def main() -> int:
    rows = collect()
    if not rows:
        print(f"No metrics.json found under {EXP_DIR}/*/runs")
        return 1

    summary = aggregate(rows)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = EXP_DIR / "summary_ext.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# 拓展实验汇总（由 scripts/summarize_ext.py 生成，勿手改）",
        "",
        "| 实验 | 种子数 | 测试准确率 | Macro-F1 | 平均选样耗时(s) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        accuracy = _format_mean_std(row["mean_accuracy"], row["std_accuracy"])
        macro = _format_mean_std(row["mean_macro_f1"], row["std_macro_f1"])
        selection = row["mean_selection_seconds"]
        selection_text = "—" if selection is None else f"{float(selection):.4f}"
        lines.append(
            f"| {row['experiment']} | {row['seeds']} | {accuracy} | "
            f"{macro} | {selection_text} |"
        )
    md_path = EXP_DIR / "summary_ext.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary -> {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
