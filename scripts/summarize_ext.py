"""汇总 results_exp 下的拓展实验结果（标签知情对照与长尾池）。

主矩阵汇总仍走 ``scripts/summarize.py``（它只扫 ``results/runs``）。本脚本只扫
``results_exp/<tag>/runs/*/metrics.json``，产物写到
``results_exp/summary_ext.{csv,md}``，不触碰主表与 ``results/summary.csv``。

去重口径：同一实验里，若两次运行的「选中集合」与训练种子都相同，只算一次
独立运行。RDSS 的选样是确定性的（索引里 ``seed_used=false``），长尾池上三个
选择种子选出的集合完全相同，因此 ``rdss_lt_m250`` 三个 run 合并为 n=1。

用法（在仓库根目录）::

    python scripts/summarize_ext.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "results_exp"


def _indices_signature(tag: str, payload: dict[str, object]) -> str | None:
    """返回选中集合的摘要；找不到对应索引文件时返回 None（不去重）。"""
    indices_dir = EXP_DIR / tag / "indices"
    selection = payload["selection"]
    assert isinstance(selection, dict)
    seed = payload["seed_select"]
    method = selection["method"]
    budget = selection["budget"]
    candidates = (
        indices_dir / f"{payload['experiment']}_seed{seed}.json",
        indices_dir / f"{method}_m{budget}_seed{seed}.json",
    )
    for path in candidates:
        if path.exists():
            indices = json.loads(path.read_text(encoding="utf-8"))["indices"]
            text = ",".join(str(i) for i in sorted(indices))
            return hashlib.sha256(text.encode("utf-8")).hexdigest()
    return None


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
        tag = path.relative_to(EXP_DIR).parts[0]
        metrics = payload["metrics"]
        rows.append(
            {
                "tag": tag,
                "experiment": experiment,
                "seed_select": payload["seed_select"],
                "seed_train": payload.get("seed_train"),
                "method": payload["selection"]["method"],
                "budget": payload["selection"]["budget"],
                "test_accuracy": metrics["test_accuracy"],
                "macro_f1": metrics.get("macro_f1"),
                "selection_seconds": metrics.get("selection_seconds"),
                "git_commit": payload.get("git_commit", "unknown"),
                "signature": _indices_signature(tag, payload),
            }
        )
    return rows


def dedupe(
    rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """去掉「选中集合与训练种子都相同」的重复运行，返回保留的行与剔除统计。"""
    seen: set[tuple[object, ...]] = set()
    kept: list[dict[str, object]] = []
    dropped: dict[str, int] = defaultdict(int)
    for row in rows:
        signature = row["signature"]
        if signature is None:
            kept.append(row)
            continue
        key = (row["experiment"], signature, row["seed_train"])
        if key in seen:
            dropped[str(row["experiment"])] += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, dict(dropped)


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
    rows, dropped = dedupe(collect())
    if not rows:
        print(f"No metrics.json found under {EXP_DIR}/*/runs")
        return 1
    for experiment, count in sorted(dropped.items()):
        print(f"dedupe: {experiment} 剔除 {count} 条集合与训练种子均相同的重复运行")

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
        "| 实验 | 独立运行数 | 测试准确率 | Macro-F1 | 平均选样耗时(s) |",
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
    lines += [
        "",
        "独立运行数：选中集合与训练种子均相同的重复运行只计一次。RDSS 选样是"
        "确定性的（`seed_used=false`），长尾池上三个选择种子选出同一集合，"
        "故 `rdss_lt_m250` 实为 n=1。",
    ]
    md_path = EXP_DIR / "summary_ext.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary -> {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
