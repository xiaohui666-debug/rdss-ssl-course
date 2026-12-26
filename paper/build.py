"""编译正文并拼接课程封面。

用法（在仓库根目录）：
    python paper/build.py
    PAPER_OUT_NAME="姓名-学号.pdf" python paper/build.py   # 指定成品名

产物：
    paper/build/main.pdf          正文（不含封面）
    paper/dist/<成品名>.pdf        最终交付（第 1 页为封面），默认 paper.pdf

成品含姓名与学号，不入库（.gitignore 已排除 paper/dist/）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pymupdf

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
BUILD = PAPER / "build"
DIST = PAPER / "dist"
COVER = ROOT / "assets" / "cover.pdf"
OUT_NAME = os.environ.get("PAPER_OUT_NAME", "paper.pdf")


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
    cover = pymupdf.open(COVER)
    body_doc = pymupdf.open(body)
    output = pymupdf.open()
    output.insert_pdf(cover)
    output.insert_pdf(body_doc)
    # insert_pdf 只搬页面、不搬大纲，这里补上：正文书签页码整体后移封面页数
    offset = cover.page_count
    toc = [[1, "封面", 1]]
    toc += [[lvl, title, page + offset] for lvl, title, page in body_doc.get_toc()]
    output.set_toc(toc)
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
