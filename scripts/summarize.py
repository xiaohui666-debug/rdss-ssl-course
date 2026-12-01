"""汇总 results/runs 下的 metrics.json，生成 CSV 与 Markdown 主表。

主表必须由脚本生成，禁止手工抄写均值。
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def collect(runs_dir: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(runs_dir.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": payload["experiment"],
                "seed": payload["seed_select"],
                "method": payload["selection"]["method"],
                "budget": payload["selection"]["budget"],
                "test_accuracy": payload["metrics"]["test_accuracy"],
                "train_seconds": payload["metrics"].get("train_seconds"),
                "git_commit": payload.get("git_commit", "unknown"),
            }
        )
    return rows


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["experiment"])].append(float(row["test_accuracy"]))
    summary = []
    for name, values in sorted(grouped.items()):
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        summary.append(
            {
                "experiment": name,
                "seeds": len(values),
                "mean_accuracy": statistics.mean(values),
                "std_accuracy": std,
            }
        )
    return summary


def main() -> int:
    runs_dir = Path("results/runs")
    rows = collect(runs_dir)
    if not rows:
        print(f"No metrics.json found under {runs_dir}")
        return 1

    summary = aggregate(rows)
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# 主结果（由 scripts/summarize.py 生成）",
        "",
        "| 实验 | 种子数 | 测试准确率（均值 ± 标准差） |",
        "| --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {row['experiment']} | {row['seeds']} | "
            f"{row['mean_accuracy']:.4f} ± {row['std_accuracy']:.4f} |"
        )
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary -> {results_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
