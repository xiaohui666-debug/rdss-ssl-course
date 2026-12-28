"""编译正文并拼接课程封面。

用法（在仓库根目录）：
    python paper/build.py
    PAPER_OUT_NAME="姓名学号-姓名学号-姓名学号.pdf" python paper/build.py   # 覆盖成品名

产物：
    paper/build/main.pdf          正文（不含封面）
    paper/dist/<成品名>.pdf        最终交付（第 1 页为封面），默认 paper.pdf

成品名可写在本地文件 paper/out_name.txt（一行，不随仓库分发）；
该文件与 paper/dist/ 均已被 .gitignore 排除，姓名学号不会进入仓库。
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pymupdf

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
BUILD = PAPER / "build"
DIST = PAPER / "dist"
COVER = ROOT / "assets" / "cover.pdf"


def _local_out_name() -> str:
    """读取本地成品名文件；不存在或为空时回退到 paper.pdf。"""
    local = PAPER / "out_name.txt"
    if local.exists():
        name = local.read_text(encoding="utf-8").strip()
        if name:
            return name
    return "paper.pdf"


OUT_NAME = os.environ.get("PAPER_OUT_NAME") or _local_out_name()


def compile_body() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    command = [
        "latexmk",
        "-xelatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-outdir={BUILD}",
        "main.tex",
    ]
    result = subprocess.run(command, cwd=PAPER, text=True)
    body = BUILD / "main.pdf"
    if result.returncode != 0 or not body.exists():
        raise SystemExit("正文编译失败，请查看 paper/build/main.log")
    return body


def splice(body: Path) -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    output = pymupdf.open()
    cover = pymupdf.open(COVER)
    body_doc = pymupdf.open(body)
    output.insert_pdf(cover)
    output.insert_pdf(body_doc)
    # insert_pdf 只搬页面、不搬大纲，这里补上：正文书签页码整体后移封面页数
    offset = cover.page_count
    toc = [[1, "封面", 1]]
    toc += [[lvl, title, page + offset] for lvl, title, page in body_doc.get_toc()]
    output.set_toc(toc)
    # 写入 PDF 元数据：正文由 XeLaTeX 编译、封面与正文由 PyMuPDF 合并
    now = datetime.now().astimezone()
    tz = now.strftime("%z")
    pdf_date = now.strftime("D:%Y%m%d%H%M%S") + tz[:3] + "'" + tz[3:] + "'"
    output.set_metadata(
        {
            "title": "低标注预算下的半监督样本选择：RDSS 的缩小预算复现与诊断",
            "author": "区颖欣；黄逸云；邓晓慧",
            "subject": "深度学习课程期末项目复现报告",
            "keywords": "半监督学习；样本选择；RDSS；FixMatch；复现研究",
            "creator": "XeLaTeX with hyperref (ctex) / LaTeX",
            "producer": "PyMuPDF",
            "creationDate": pdf_date,
            "modDate": pdf_date,
        }
    )
    target = DIST / OUT_NAME
    output.save(target)
    print(f"正文页数：{pymupdf.open(body).page_count}")
    print(f"成品页数：{output.page_count}")
    print(f"输出：{target}")
    return target


def main() -> None:
    if not COVER.exists():
        raise SystemExit(f"找不到封面：{COVER}")
    splice(compile_body())


if __name__ == "__main__":
    sys.exit(main())
