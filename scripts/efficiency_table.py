"""T3 效率表：选样耗时 / 训练耗时 / 单步耗时，按 方法 × 预算 汇总。

数据来源
--------
- 选样耗时：``results/indices/<method>_m<budget>_seed<sel>.json``
  的 ``selection_seconds``
- 训练耗时：``results/runs/<experiment>_sel<sel>_trn<trn>/metrics.json`` 的
  ``metrics.train_seconds`` 与 ``train.steps``

约定
----
- 只统计正式组（跳过 ``pilot_`` / ``ref_`` 前缀，以及目录名与 experiment 字段
  不一致的探针组，如 ``ref_mu1_kcenter_m250_sel0_trn0``）。
- RDSS 选样是确定性的，同一 (method, budget, sel) 的多组训练共用一次选样，
  故选样耗时按**索引文件**计数，不按 run 重复累加。
- 单步耗时 = train_seconds * 1000 / steps（毫秒），用于横向比较两预算。

用法
----
    python scripts/efficiency_table.py            # 写到 results/t3_efficiency.{md,csv}
"""

from __future__ import annotations

import csv
import glob
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
INDICES = ROOT / "results" / "indices"
OUT_MD = ROOT / "results" / "t3_efficiency.md"
OUT_CSV = ROOT / "results" / "t3_efficiency.csv"

METHODS = ("random", "kcenter", "rdss")
BUDGETS = (250, 1000)


def load_runs():
    rows = []
    for path in sorted(RUNS.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        exp = payload.get("experiment", "")
        if exp.startswith(("pilot_", "ref_")):
            continue
        sel, trn = payload["seed_select"], payload["seed_train"]
        if path.parent.name != f"{exp}_sel{sel}_trn{trn}":
            continue  # 探针组，experiment 与目录名不一致
        hist = payload["metrics"].get("history") or []
        steps = payload["train"]["steps"]
        rows.append(
            dict(
                experiment=exp,
                method=payload["selection"]["method"],
                budget=int(payload["selection"]["budget"]),
                sel=sel,
                trn=trn,
                train_s=payload["metrics"]["train_seconds"],
                steps=steps,
                ms_per_step=payload["metrics"]["train_seconds"] * 1000.0 / steps,
                acc=payload["metrics"]["test_accuracy"],
                n_hist=len(hist),
            )
        )
    return rows


def selection_seconds(method: str, budget: int) -> list[float]:
    """默认 α 的选样耗时；α 消融索引（``_a0`` / ``_a1`` 等）不计入。"""
    pattern = str(INDICES / f"{method}_m{budget}_seed*.json")
    default_only = re.compile(rf"^{method}_m{budget}_seed\d+\.json$")
    out = []
    for f in sorted(glob.glob(pattern)):
        if not default_only.match(Path(f).name):
            continue
        payload = json.loads(Path(f).read_text(encoding="utf-8"))
        sec = payload.get("selection_seconds")
        if sec is not None:
            out.append(float(sec))
    return out


def main() -> int:
    runs = load_runs()
    if not runs:
        print("[error] results/runs 下没有正式组")
        return 1

    lines = []
    csv_rows = []
    lines.append(
        "| 预算 | 方法 | n | 选样耗时 (s) | 训练耗时 (min) | 单步 (ms) | 测试准确率 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for budget in BUDGETS:
        for method in METHODS:
            subset = [
                r for r in runs if r["budget"] == budget and r["method"] == method
            ]
            if not subset:
                continue
            sel_s = selection_seconds(method, budget)
            tr_min = [r["train_s"] / 60.0 for r in subset]
            ms = [r["ms_per_step"] for r in subset]
            accs = [r["acc"] for r in subset]
            sel_txt = (
                f"{st.mean(sel_s):.2f}（{st.stdev(sel_s):.2f}，{len(sel_s)} 次）"
                if len(sel_s) > 1
                else f"{sel_s[0]:.2f}（1 次）"
                if sel_s
                else "—"
            )
            lines.append(
                f"| {budget} | {method} | {len(subset)} | {sel_txt} | "
                f"{st.mean(tr_min):.1f} ± {st.stdev(tr_min):.1f} | "
                f"{st.mean(ms):.2f} | "
                f"{st.mean(accs) * 100:.2f} ± {st.stdev(accs) * 100:.2f} |"
            )
            csv_rows.append(
                dict(
                    budget=budget,
                    method=method,
                    n=len(subset),
                    select_seconds_mean=round(st.mean(sel_s), 3) if sel_s else "",
                    select_seconds_sd=round(st.stdev(sel_s), 3)
                    if len(sel_s) > 1
                    else "",
                    select_n=len(sel_s),
                    train_min_mean=round(st.mean(tr_min), 2),
                    train_min_sd=round(st.stdev(tr_min), 2),
                    ms_per_step_mean=round(st.mean(ms), 3),
                    acc_mean=round(st.mean(accs), 4),
                    acc_sd=round(st.stdev(accs), 4),
                )
            )

    # 复现性：所有组应记录 256 个 history 点
    bad_hist = sorted(r["experiment"] for r in runs if r["n_hist"] != 256)
    steps_set = sorted({r["steps"] for r in runs})

    header = [
        "# T3 效率表",
        "",
        "由 `python scripts/efficiency_table.py` 生成，勿手改。",
        "",
        f"- 正式组 {len(runs)} 组；训练步数 {steps_set}；"
        f"history 点数异常组：{bad_hist or '无'}",
        "- 选样耗时取自索引文件 `selection_seconds`"
        "（RDSS 同一选择种子多组训练共用一次选样）",
        "- 单步 = train_seconds × 1000 / steps",
        "",
    ]
    OUT_MD.write_text("\n".join(header + lines) + "\n", encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n".join(lines))
    print(f"\n[written] {OUT_MD.relative_to(ROOT)}  {OUT_CSV.relative_to(ROOT)}")
    if bad_hist:
        print(f"[warn] history 点数不为 256：{bad_hist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
