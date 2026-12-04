"""汇总 results/runs 下的 metrics.json，生成 CSV 与 Markdown 主表。

主表必须由脚本生成，禁止手工抄写均值。两类历史口径残留会被排除：

* 目录名与 ``experiment`` 字段不一致（如 ``ref_mu1_kcenter_m250_sel0_trn0`` 的
  ``experiment`` 仍写成 ``kcenter_m250``），否则会混进同名实验的均值；
* ``experiment`` 以 ``pilot_`` 开头的早期探路组（2^17 步 + 补集池），它们只用于
  D-09 的欠训练论证，不属于主矩阵。

两种情况都会打印 skip 原因，便于核查。
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

# 早期探路组：2^17 步 + 补集池，与定版配方双重不兼容，不进主表。
EXCLUDED_PREFIXES = ("pilot_",)


def collect(runs_dir: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(runs_dir.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiment = str(payload["experiment"])
        if experiment.startswith(EXCLUDED_PREFIXES):
            print(f"skip {path.parent.name}: 早期探路组，不进主表")
            continue
        expected = f"{experiment}_sel{payload['seed_select']}"
        expected += f"_trn{payload.get('seed_train')}"
        if path.parent.name != expected:
            print(f"skip {path.parent.name}: 目录名与 experiment 字段不一致")
            continue
        metrics = payload["metrics"]
        rows.append(
            {
                "experiment": payload["experiment"],
                "seed_select": payload["seed_select"],
                "seed_train": payload.get("seed_train"),
                "method": payload["selection"]["method"],
                "budget": payload["selection"]["budget"],
                "test_accuracy": metrics["test_accuracy"],
                "macro_f1": metrics.get("macro_f1"),
                "selection_seconds": metrics.get("selection_seconds"),
                "train_seconds": metrics.get("train_seconds"),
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
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary -> {results_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
