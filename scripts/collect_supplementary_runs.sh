#!/usr/bin/env bash
# Collect supplementary runs (alpha ablation + model-error analysis) from the
# container into the repo, WITHOUT touching results/runs/.
#
# Why the separate directories matter: the error-analysis runs reuse the exact
# same run names as the main matrix (random_m250_sel0_trn0, ...). Copying them
# into results/runs/ would silently overwrite the main-matrix originals, so the
# only safe layout is a sibling directory.
#
# Usage:  bash scripts/collect_supplementary_runs.sh [--host rdss] [--skip-pull]
#                                                    [--require-repl]
#   --skip-pull     只校验本地已有文件，不连容器
#   --require-repl  要求 m1000 的 α=0 / α=1 各有 trn0/1/2（复现完成后的最终校验）
set -euo pipefail

HOST=${RDSS_HOST:-rdss}
SKIP_PULL=0
REQUIRE_REPL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST=$2; shift 2 ;;
        --skip-pull) SKIP_PULL=1; shift ;;
        --require-repl) REQUIRE_REPL=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

pull() {  # remote results dir -> local dir
    local src=$1 dst=$2
    mkdir -p "$dst"
    echo "[pull] $HOST:$src -> $dst"
    # The clone may not have results/runs yet (it is created on first write).
    ssh "$HOST" "mkdir -p $src && tar czf - -C $src ." | tar xzf - -C "$dst"
}

# 误差分析组在副本里的目录名与主矩阵**完全相同**（kcenter_m250_sel0_trn0），
# 直接拉下来既无法与主矩阵区分，也不符合“加 _err 后缀”的入库约定。
# 因此先拉进暂存目录，再统一加后缀复制；model.pt（4.6 MB/组）不入库。
pull_err() {
    local stage=results/runs_err/.staging d name target
    rm -rf "$stage"
    mkdir -p "$stage"
    echo "[pull] $HOST:/data/exps/err_ana_repo/results/runs -> results/runs_err/*_err（排除 model.pt）"
    # tar 读到正在写入的文件时会返回 1（"file changed as we read it"），
    # 训练仍在进行时属正常，降级为警告，产物仍以 python 校验为准。
    ssh "$HOST" "tar czf - --exclude=model.pt -C /data/exps/err_ana_repo/results/runs ." \
        | tar xzf - -C "$stage" || echo "[warn] 拉取误差分析产物时 tar 返回非 0（可能读到了正在写入的文件）"
    for d in "$stage"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        case "$name" in
            *_err) target="results/runs_err/$name" ;;
            *)     target="results/runs_err/${name}_err" ;;
        esac
        mkdir -p "$target"
        cp -r "$d". "$target"/
    done
    rm -rf "$stage"
}

# Error analysis lives at /data/exps/err_ana_repo, alpha ablation at
# /data/exps/ablate_repo; both are independent clones with their own results/.
if [ "$SKIP_PULL" -eq 1 ]; then
    echo "[pull] skipped (--skip-pull), validating existing files only"
else
    pull_err
    pull /data/exps/ablate_repo/results/runs results/runs_ablate
    # α 索引：只拉 *_a*.json，避免覆盖主矩阵索引（同名文件内容本来一致，但少动为妙）
    echo "[pull] $HOST:/data/exps/ablate_repo/results/indices -> results/indices (仅 *_a*)"
    ssh "$HOST" "cd /data/exps/ablate_repo/results/indices && tar czf - \$(ls *_a*.json)" \
        | tar xzf - -C results/indices
fi

REQUIRE_REPL="$REQUIRE_REPL" python - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

fail = []
warn = []
require_repl = os.environ.get("REQUIRE_REPL") == "1"

# ---------------------------------------------------------------- 1) 误差分析
err_dir = Path("results/runs_err")
err_runs = sorted(err_dir.glob("*/metrics.json"))
print(f"[check] runs_err: {len(err_runs)} runs")
if len(err_runs) != 3:
    fail.append(f"runs_err 期望 3 组，实际 {len(err_runs)}")

err_cases = {}   # (experiment, sel, trn) -> accuracy
for p in err_runs:
    payload = json.loads(p.read_text())
    m = payload["metrics"]
    name = payload.get("experiment", p.parent.name)
    fe = m.get("final_eval")
    if not fe:
        fail.append(f"{p.parent.name}: 缺少 final_eval（detailed-eval 未生效）")
        continue
    cm = fe["confusion_matrix"]
    rec = fe["per_class_recall"]
    if len(cm) != 10 or any(len(r) != 10 for r in cm):
        fail.append(f"{p.parent.name}: 混淆矩阵不是 10x10")
    if len(rec) != 10:
        fail.append(f"{p.parent.name}: 每类召回不是 10 项")
    if not p.parent.name.endswith("_err"):
        fail.append(f"{p.parent.name}: 目录名缺少 _err 后缀（会与主矩阵撞名）")
    err_cases[(name, payload["seed_select"], payload["seed_train"])] = m["test_accuracy"]
    print(f"  {p.parent.name}: acc={m['test_accuracy']*100:.2f} "
          f"min_recall={min(rec):.3f} support={sum(fe['per_class_support'])}")

# ---------------------------------------------------------------- 2) α 消融
# 消融组的 experiment 名形如 ablate_alpha0_m250 / ablate_alpha098_m1000；
# 索引文件名后缀是 _a0 / _a0p98 / _a1（见 cli.py 的 f"_a{alpha:g}".replace(".", "p")）
# 两种写法都收：配置里是 alpha098，目录名也可能写成 alpha0p98
TAG2ALPHA = {"alpha0": 0.0, "alpha098": 0.98, "alpha0p98": 0.98, "alpha1": 1.0}
IDX_SUFFIX = {"alpha0": "a0", "alpha098": "a0p98", "alpha0p98": "a0p98", "alpha1": "a1"}
ABL_RE = re.compile(r"^ablate_(?P<tag>alpha0p98|alpha098|alpha0|alpha1)_m(?P<budget>\d+)$")

abl_dir = Path("results/runs_ablate")
abl_runs = sorted(abl_dir.glob("*/metrics.json"))
print(f"[check] runs_ablate: {len(abl_runs)} runs")

seen = set()
for p in abl_runs:
    payload = json.loads(p.read_text())
    m, sel, trn = payload["metrics"], payload["seed_select"], payload["seed_train"]
    exp = payload.get("experiment", "")
    mt = ABL_RE.match(exp)
    if not mt:
        fail.append(f"{p.parent.name}: experiment 名不符合 ablate_alpha*_m<budget>：{exp!r}")
        continue
    tag, budget = mt["tag"], int(mt["budget"])
    alpha = TAG2ALPHA[tag]

    # 目录名必须与 experiment 自洽（与 summarize.py 的校验同一原则）
    expect_dir = f"{exp}_sel{sel}_trn{trn}"
    if p.parent.name != expect_dir:
        fail.append(f"{p.parent.name}: 目录名与 experiment/种子字段不一致，应为 {expect_dir}")

    # metrics 不记录 alpha（cli.py 只把它写进索引文件），故以索引为准做交叉核对
    idx_path = Path("results/indices") / f"rdss_m{budget}_seed{sel}_a{IDX_SUFFIX[tag][1:]}.json"
    if not idx_path.exists():
        fail.append(f"{p.parent.name}: 缺索引 {idx_path.name}，无法核对 alpha")
    else:
        idx_alpha = json.loads(idx_path.read_text()).get("alpha")
        if idx_alpha is None or abs(float(idx_alpha) - alpha) > 1e-9:
            fail.append(f"{p.parent.name}: 索引记录的 alpha={idx_alpha} 与配置期望 {alpha} 不符")

    # 训练配方必须与主矩阵一致，否则 α 差异不能只用 α 解释
    t = payload["train"]
    for k, v in dict(steps=262144, batch_size=64, lr=0.03, weight_decay=0.0005,
                     tau=0.95, lambda_u=1.0).items():
        if abs(float(t[k]) - float(v)) > 1e-12:
            fail.append(f"{p.parent.name}: {k}={t[k]} 与主矩阵 {v} 不一致")

    seen.add((budget, alpha, trn))
    print(f"  {p.parent.name}: acc={m['test_accuracy']*100:.2f} "
          f"alpha={alpha} steps={t['steps']} commit={payload['git_commit'][:7]}")

# 必需的基线组合（复现完成前后都必须有）
required = {(250, 0.0, 0), (250, 1.0, 0),
            (1000, 0.0, 0), (1000, 0.98, 0), (1000, 1.0, 0)}
missing = sorted(required - seen)
if missing:
    fail.append(f"缺少必需组合 (budget, alpha, trn)：{missing}")

# 极值复现：m1000 的 α=0 与 α=1 各 3 个训练种子
repl = {(1000, 0.0, t) for t in (0, 1, 2)} | {(1000, 1.0, t) for t in (0, 1, 2)}
repl_missing = sorted(repl - seen)
if repl_missing:
    msg = f"α 极值复现未齐（缺 {repl_missing}）"
    (fail if require_repl else warn).append(msg)

# ---------------------------------------------------------------- 3) 与主矩阵对拍
main = {}
for p in Path("results/runs").glob("*/metrics.json"):
    d = json.loads(p.read_text())
    exp, sel, trn = d["experiment"], d["seed_select"], d["seed_train"]
    if exp.startswith("pilot_"):
        continue
    # 目录名与 experiment 字段不一致的（如 ref_mu1_kcenter_m250_sel0_trn0 的
    # experiment 写的是 kcenter_m250）必须跳过，否则会用 78.46% 去覆盖同名的
    # 主矩阵 kcenter 组，制造假 MISMATCH——这正是旧版 summarize.py 踩过的坑。
    if p.parent.name != f"{exp}_sel{sel}_trn{trn}":
        continue
    main[(exp, sel, trn)] = d["metrics"]["test_accuracy"]

print("[xcheck] 误差分析组 vs 主矩阵同名组（按 experiment + 种子匹配）")
for key, got in err_cases.items():
    if key not in main:
        fail.append(f"误差分析组 {key} 在主矩阵里找不到对应 run")
        continue
    delta = abs(got - main[key]) * 100
    flag = "OK" if delta < 1e-9 else "MISMATCH"
    print(f"  {key[0]} sel{key[1]}/trn{key[2]}: err={got*100:.2f} "
          f"main={main[key]*100:.2f} delta={delta:.4f} {flag}")
    if delta >= 1e-9:
        fail.append(f"{key}: 误差分析组与主矩阵精度不一致 {delta:.4f} 点")

if warn:
    print("\n[WARN]")
    for w in warn:
        print("  -", w)
if fail:
    print("\n[FAIL]")
    for f in fail:
        print("  -", f)
    sys.exit(1)
print("\n[PASS] 补充实验产物完整、配方一致，且误差分析组与主矩阵逐位相同")
PY
