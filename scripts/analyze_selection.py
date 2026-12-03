"""选择端失败分析：类覆盖、类分布偏移、选中集紧致度与池覆盖度。

对应指导书“误差或失败分析”中的**选择端**部分：不训练模型，只回答
“选出来的 250/1000 张是否在类别上均衡、是否扎堆、是否覆盖了未标注池”。

用法::

    PYTHONPATH=src python scripts/analyze_selection.py --budget 250 1000 \
        --out results/selection_analysis.md

脚本自动扫描 ``results/indices/`` 下的全部索引文件，文件名需符合
``{method}_m{budget}_seed{seed}[_a{alpha}].json``（``_a0p9`` 表示 α=0.9）。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rdss.config import load_config
from rdss.data import load_cifar10
from rdss.diagnostics import diagnose_selection

INDEX_PATTERN = re.compile(
    r"^(?P<method>[a-z]+)_m(?P<budget>\d+)_seed(?P<seed>\d+)"
    r"(?:_a(?P<alpha>[\dp]+))?\.json$"
)


def class_tv_distance(
    counts: list[int], labels: np.ndarray, num_classes: int = 10
) -> float:
    """选中集类分布与全集类分布的总变差距离，0 表示完全一致。"""
    selected = np.asarray(counts, dtype=np.float64)
    total = selected.sum()
    if total <= 0:
        raise ValueError("选中集为空，无法计算类分布")
    p = selected / total
    q = np.bincount(labels, minlength=num_classes).astype(np.float64)
    q = q / q.sum()
    return float(0.5 * np.abs(p - q).sum())


def _parse_alpha(token: str | None) -> float | None:
    if token is None:
        return None
    return float(token.replace("p", "."))


def discover(indices_dir: Path, budget: int | None) -> list[dict[str, object]]:
    """扫描索引目录，按文件名解析出 method/budget/seed/alpha。"""
    entries: list[dict[str, object]] = []
    for path in sorted(indices_dir.glob("*.json")):
        match = INDEX_PATTERN.match(path.name)
        if match is None:
            continue
        parsed_budget = int(match.group("budget"))
        if budget is not None and parsed_budget != budget:
            continue
        entries.append(
            {
                "path": path,
                "method": match.group("method"),
                "budget": parsed_budget,
                "seed": int(match.group("seed")),
                "alpha": _parse_alpha(match.group("alpha")),
            }
        )
    return entries


def analyze(
    features: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    num_classes: int = 10,
) -> dict[str, object]:
    """对单个索引做完整诊断，返回可直接写进 JSON 的扁平字典。"""
    unselected = np.setdiff1d(np.arange(labels.size), indices)
    report = diagnose_selection(
        features, labels, indices, unselected, num_classes=num_classes
    )
    counts = [int(value) for value in report["class_counts"]]
    nn = report["selected_nn_distance"]
    pool = report.get("pool_coverage", {})
    nonzero = [value for value in counts if value > 0]
    return {
        "budget": int(report["budget"]),
        "class_counts": counts,
        "class_coverage": int(report["class_coverage"]),
        "class_min": int(min(counts)),
        "class_max": int(max(counts)),
        "class_imbalance": float(max(counts) / max(min(nonzero), 1)),
        "class_tv_distance": class_tv_distance(counts, labels, num_classes),
        "duplicate_feature_copies": int(report["duplicate_feature_copies"]),
        "selected_nn_median": float(nn["median"]),
        "selected_nn_p90": float(nn["p90"]),
        "pool_coverage_median": float(pool["median"]) if pool else None,
        "pool_coverage_p90": float(pool["p90"]) if pool else None,
    }


def _format_alpha(alpha: float | None) -> str:
    return "default" if alpha is None else f"{alpha:g}"


def _aggregate(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """按 method × budget × alpha 聚合跨种子的均值与标准差。"""
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            str(row["method"]),
            int(row["budget"]),
            _format_alpha(row["alpha"]),
        )
        grouped.setdefault(key, []).append(row)

    summary: dict[str, dict[str, float]] = {}
    metrics = (
        "class_coverage",
        "class_min",
        "class_max",
        "class_imbalance",
        "class_tv_distance",
        "duplicate_feature_copies",
        "selected_nn_median",
        "pool_coverage_median",
    )
    for (method, budget, alpha), group in grouped.items():
        name = f"{method}_m{budget}_a{alpha}"
        stats: dict[str, float] = {"n": float(len(group))}
        for metric in metrics:
            values = [
                float(row[metric]) for row in group if row.get(metric) is not None
            ]
            if not values:
                continue
            stats[f"{metric}_mean"] = float(np.mean(values))
            stats[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        summary[name] = stats
    return summary


def to_markdown(rows: list[dict[str, object]], summary: dict[str, dict]) -> str:
    lines = [
        "# 选择端失败分析",
        "",
        "由 `scripts/analyze_selection.py` 生成，不要手工编辑。",
        "特征为 L2 归一化 CLIP ViT-B/32（`cifar10_clip_vit_b32_l2.npy`），",
        "因此 NN 与池覆盖的单位是 L2 空间欧氏距离。",
        "",
        "## 逐索引明细",
        "",
        "| 方法 | m | 种子 | α | 覆盖类 | 最少/最多 | 失衡 | TV | 重复 |"
        " NN 中位 | 池覆盖 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['budget']} | {row['seed']} | "
            f"{_format_alpha(row['alpha'])} | {row['class_coverage']} | "
            f"{row['class_min']}/{row['class_max']} | "
            f"{row['class_imbalance']:.2f} | {row['class_tv_distance']:.4f} | "
            f"{row['duplicate_feature_copies']} | "
            f"{row['selected_nn_median']:.4f} | "
            f"{row['pool_coverage_median']:.4f} |"
        )

    lines += [
        "",
        "## 跨种子聚合（mean ± std）",
        "",
        "| 组 | n | 覆盖类数 | 失衡比 | 类分布 TV | 选中集 NN 中位 | 池覆盖中位 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, stats in summary.items():
        lines.append(
            f"| {name} | {int(stats['n'])} | "
            f"{stats.get('class_coverage_mean', 0):.2f} ± "
            f"{stats.get('class_coverage_std', 0):.2f} | "
            f"{stats.get('class_imbalance_mean', 0):.2f} ± "
            f"{stats.get('class_imbalance_std', 0):.2f} | "
            f"{stats.get('class_tv_distance_mean', 0):.4f} ± "
            f"{stats.get('class_tv_distance_std', 0):.4f} | "
            f"{stats.get('selected_nn_median_mean', 0):.4f} ± "
            f"{stats.get('selected_nn_median_std', 0):.4f} | "
            f"{stats.get('pool_coverage_median_mean', 0):.4f} ± "
            f"{stats.get('pool_coverage_median_std', 0):.4f} |"
        )

    lines += [
        "",
        "## 指标读法",
        "",
        "- **覆盖类数**：选中集覆盖了多少个类别（满分 10）。低于 10 表示有类完全缺席。",
        "- **失衡比**：最多类 / 最少类（仅统计非空类），1.0 为完全均衡。",
        "- **类分布 TV**：选中集类分布与全集类分布的总变差距离，0 为按比例抽样，",
        "  1 为完全错开；期望值随 m 变化，不同预算之间不可直接比较。",
        "- **重复副本**：选中集中完全相同的特征行多出来的份数，反映“重复样本占坑”。",
        "- **选中集 NN 中位**：被选样本彼此之间的最近邻距离，偏小说明扎堆。",
        "- **池覆盖中位**：每个未选中样本到最近被选样本的距离中位数，偏小说明覆盖好。",
        "",
        "这些指标只描述“选样本身”，不能单独证明模型精度差异；",
        "它们用于判断精度差距来自选择问题、特征问题还是半监督优化问题（指导书口径）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="选择端失败分析")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/fixmatch_base.yaml"),
        help="用于定位特征、数据与索引目录的配置",
    )
    parser.add_argument("--features", type=Path, default=None, help="覆盖特征文件路径")
    parser.add_argument(
        "--budget", type=int, nargs="*", default=None, help="只分析指定预算"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/selection_analysis.md"),
        help="Markdown 输出路径（同名 .json 一并写出）",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    features_path = args.features
    if features_path is None:
        features_path = config.selection.features
        if config.selection.l2:
            features_path = features_path.with_name(
                f"{features_path.stem}_l2{features_path.suffix}"
            )
    if not features_path.exists():
        raise SystemExit(f"缺少特征文件 {features_path}")
    features = np.load(features_path).astype(np.float32)

    _, labels, _, _ = load_cifar10(config.data_root)
    if labels.size != features.shape[0]:
        raise SystemExit(
            f"特征行数 {features.shape[0]} 与训练集样本数 {labels.size} 不一致"
        )

    entries = discover(config.indices_dir, None)
    if args.budget:
        allowed = set(args.budget)
        entries = [entry for entry in entries if entry["budget"] in allowed]
    if not entries:
        raise SystemExit(f"{config.indices_dir} 下没有匹配的索引文件")

    rows: list[dict[str, object]] = []
    for entry in entries:
        payload = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
        indices = np.asarray(payload["indices"], dtype=np.int64)
        record = analyze(features, labels, indices, config.num_classes)
        record.update(
            {
                "method": entry["method"],
                "budget": entry["budget"],
                "seed": entry["seed"],
                "alpha": entry["alpha"],
                "source": Path(entry["path"]).name,
            }
        )
        rows.append(record)
        print(
            f"{record['source']:32s} 覆盖={record['class_coverage']:2d} "
            f"TV={record['class_tv_distance']:.4f} "
            f"失衡={record['class_imbalance']:.2f} "
            f"NN={record['selected_nn_median']:.4f}"
        )

    summary = _aggregate(rows)
    markdown = to_markdown(rows, summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    payload_path = args.out.with_suffix(".json")
    payload_path.write_text(
        json.dumps(
            {
                "features": str(features_path),
                "rows": rows,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n-> {args.out}\n-> {payload_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
