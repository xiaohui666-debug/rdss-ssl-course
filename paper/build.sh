#!/usr/bin/env bash
# 构建课程论文 PDF：编译 NeurIPS 正文，再把官方封面（原样、不重排）拼为第 1 页。
# 用法：bash build.sh
# 产物：main.pdf（封面 + 正文）；main_body.pdf 为无封面的中间产物。
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"

if [ ! -f cover.pdf ]; then
  echo "缺少 cover.pdf：请把课程封面 PDF 原样放到 paper/cover.pdf（不得重排或改动）" >&2
  exit 1
fi

pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_body main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_body main.tex >/dev/null

if grep -qE "^!|Overfull|undefined references" main_body.log; then
  echo "编译告警未清零，请检查 main_body.log：" >&2
  grep -nE "^!|Overfull|undefined references" main_body.log >&2 || true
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
    "title": "Reproducing Representative and Diverse Sample Selection on CIFAR-10",
    "author": "Yingxin Ou; Yiyun Huang; Xiaohui Deng",
    "subject": "Deep Learning course project report (NeurIPS 2024 format)",
    "keywords": f"cover-sha256:{digest}",
})
out.save("main.pdf", garbage=3, deflate=True)
print(f"main.pdf: {out.page_count} pages (1 cover + {body.page_count} body)")
print(f"cover.pdf sha256: {digest}")
PY

rm -f main_body.aux main_body.log main_body.fls main_body.fdb_latexmk
