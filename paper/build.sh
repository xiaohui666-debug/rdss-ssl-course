#!/usr/bin/env bash
# 构建课程论文 PDF：用 XeLaTeX（中文版，ctex）编译 NeurIPS 正文，
# 再把课程封面（原样、不重排）拼为第 1 页。
# 用法：bash build.sh
# 产物：main.pdf（封面 + 正文）；main_body.pdf 为无封面的中间产物。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"

if [ ! -f cover.pdf ]; then
  echo "缺少 cover.pdf：请把课程封面 PDF 原样放到 paper/cover.pdf（不得重排或改动）" >&2
  exit 1
fi

xelatex -interaction=nonstopmode -halt-on-error -jobname=main_body main.tex >/dev/null
xelatex -interaction=nonstopmode -halt-on-error -jobname=main_body main.tex >/dev/null

# 门禁：编译错误、溢出、未定义引用、缺字（中文版必须为零，缺字会静默留空）。
if grep -qE "^!|Overfull|undefined references|Missing character" main_body.log; then
  echo "编译告警未清零，请检查 main_body.log：" >&2
  grep -nE "^!|Overfull|undefined references|Missing character" main_body.log >&2 || true
  exit 1
fi

python - <<'PY'
import hashlib
import pymupdf

cover = pymupdf.open("cover.pdf")
body = pymupdf.open("main_body.pdf")
if cover.page_count != 1:
    raise SystemExit("cover.pdf 必须只有 1 页")

digest = hashlib.sha256(open("cover.pdf", "rb").read()).hexdigest()
out = pymupdf.open()
out.insert_pdf(cover, from_page=0, to_page=0)
out.insert_pdf(body)
out.set_metadata({
    "title": "缩减标注预算下 CIFAR-10 代表性-多样性样本选择的复现研究",
    "author": "区颖欣; 黄逸云; 邓晓慧",
    "subject": "深度学习课程期末项目报告（NeurIPS 2024 格式，中文版）",
    "keywords": f"cover-sha256:{digest}",
})
out.save("main.pdf", garbage=3, deflate=True)
print(f"main.pdf: {out.page_count} pages (1 cover + {body.page_count} body)")
print(f"cover.pdf sha256: {digest}")
PY

rm -f main_body.aux main_body.log main_body.fls main_body.fdb_latexmk main_body.out
