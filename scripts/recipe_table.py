"""T6 配方追溯表：每个正式 run 的关键配方与代码锚点，用于回应“结果可追溯”。

一行一个 run，直接取自 ``metrics.json``，不做任何推断：
方法 / 预算 / 两个种子 / 训练步数与 batch / lr / wd / τ / λ_u / μ / 采样池 /
特征路径 / git_commit / 创建时间 / 测试准确率。

用法
----
    python scripts/recipe_table.py     # -> results/t6_recipe.{md,csv}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT_MD = ROOT / "results" / "t6_recipe.md"
OUT_CSV = ROOT / "results" / "t6_recipe.csv"

FIELDS = [
    "experiment",
    "method",
    "budget",
    "seed_select",
    "seed_train",
    "steps",
    "batch_size",
    "lr",
    "weight_decay",
    "tau",
    "lambda_u",
    "mu",
    "unlabeled_pool",
    "features",
    "git_commit",
    "created_at",
    "test_accuracy",
]


def official_runs():
    for path in sorted(RUNS.glob("*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        exp = d.get("experiment", "")
        if exp.startswith(("pilot_", "ref_")):
            continue
        sel, trn = d["seed_select"], d["seed_train"]
        if path.parent.name != f"{exp}_sel{sel}_trn{trn}":
            continue
        yield path, d


def main() -> int:
    rows = []
    for _, d in official_runs():
        sel, tr = d["selection"], d["train"]
        rows.append(
            dict(
                experiment=d["experiment"],
                method=sel["method"],
                budget=sel["budget"],
                seed_select=d["seed_select"],
                seed_train=d["seed_train"],
                steps=tr["steps"],
                batch_size=tr["batch_size"],
                lr=tr["lr"],
                weight_decay=tr["weight_decay"],
                tau=tr["tau"],
                lambda_u=tr["lambda_u"],
                mu=tr["mu"],
                unlabeled_pool=tr.get("unlabeled_pool", ""),
                features=sel.get("features", ""),
                git_commit=d["git_commit"][:7],
                created_at=d.get("created_at", "")[:19],
                test_accuracy=round(d["metrics"]["test_accuracy"], 4),
            )
        )
    if not rows:
        print("[error] 无正式组")
        return 1

    # 自检：配方必须同质，否则“公平对照”不成立
    keys = ("steps", "batch_size", "lr", "weight_decay", "tau", "lambda_u", "mu")
    variants = {k: sorted({r[k] for r in rows}, key=str) for k in keys}
    hetero = {k: v for k, v in variants.items() if len(v) > 1}
    commits = sorted({r["git_commit"] for r in rows})

    head = [
        "# T6 配方追溯表",
        "",
        "由 `python scripts/recipe_table.py` 生成，勿手改。",
        "",
        f"- 正式组 {len(rows)} 个；代码锚点 {commits}",
        "- 配方列全部取自各 run 的 `metrics.json`，未做任何补写",
    ]
    if hetero:
        head.append(f"- ⚠️ 配方非同质：{hetero}")
    else:
        head.append("- 配方同质：" + "、".join(f"{k}={variants[k][0]}" for k in keys))
    head.append("")

    md = [
        "| run | 预算 | sel/trn | steps | bs | lr | wd | τ | λ_u | μ | commit | acc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md.append(
            f"| {r['experiment']} | {r['budget']} | "
            f"{r['seed_select']}/{r['seed_train']} | "
            f"{r['steps']} | {r['batch_size']} | {r['lr']} | {r['weight_decay']} | "
            f"{r['tau']} | {r['lambda_u']} | {r['mu']} | {r['git_commit']} | "
            f"{r['test_accuracy'] * 100:.2f} |"
        )

    OUT_MD.write_text("\n".join(head + md) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print("\n".join(head))
    print(f"[written] {OUT_MD.relative_to(ROOT)}  {OUT_CSV.relative_to(ROOT)}")
    print(f"[rows] {len(rows)}；commit 集合 {commits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
