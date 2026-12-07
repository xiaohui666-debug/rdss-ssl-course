# assets/：论文排版素材

## `cover.pdf` — 课程指定的论文封面

- 来源：指导书要求的课程封面，由成员乙从课程材料中原样拷入，**未做任何修改**。
- 规格：单页、A4（595.32 × 841.92 pt ≈ 210 × 297 mm）、94,544 字节。
- 校验：`sha256 = 73de5e9684f043633456cd4aa48a6fb343734cd380841799eb32b7a2aa45af7c`。
  与本仓库历史提交 `1b2b219:paper/cover.pdf`（已被 `git rm` 的旧草稿所用副本）**逐字节相同**，
  因此换机器、换人排版都不会出现“封面被换过”的问题。
- 命名用纯 ASCII（`cover.pdf` 而不是 `封面.pdf`）：`\includegraphics` / XeLaTeX 处理中文文件名
  容易在某些 TeX 发行版上找不到文件，拼页时也不必转义。

## 用法（封面必须出现在成品 PDF 的第 1 页）

封面是独立 PDF，不是 LaTeX 的一页。两种做法都可行，推荐第 1 种（可控、不依赖 TeX 宏包）：

1. **先编译正文、再拼封面**（本仓库旧草稿 `1b2b219:paper/build.sh` 就是这么做的）：

   ```python
   import pymupdf                      # 需 pip install pymupdf
   out = pymupdf.open()
   out.insert_pdf(pymupdf.open("assets/cover.pdf"))     # 第 1 页：封面
   out.insert_pdf(pymupdf.open("build/main_body.pdf"))  # 第 2 页起：正文
   out.save("姓名-学号.pdf")
   ```

   注意：正文单独编译时页码从 1 开始，拼上封面后**正文首页会变成物理第 2 页**。
   指导书的页数/页码要求若按物理页算，就用 `\setcounter{page}{2}` 或
   `\pagenumbering` 让正文首页显示“2”；若按正文页算，则在 `main.tex` 里保持从 1 开始，
   并在交付说明里写清“封面不计入正文页码”。

2. 用 `pdfpages` 宏包把封面插成第一页：`\includepdf[pages=1]{assets/cover.pdf}`，
   需要 `\usepackage{pdfpages}`，且要放在 `\begin{document}` 之后、正文 `\maketitle` 之前。
   这种方式封面会带上当前页眉/页码设置，通常还要 `\thispagestyle{empty}`。

## 不要做的事

- 不要改写封面内容、不要重新导出压缩（会改 sha256）、不要裁边。
- 不要把封面做成 `figure` 环境塞进正文——它必须是独立的一页。
- 旧草稿 `paper/` 已按分工删除，需要参考格式时用 `git checkout 1b2b219 -- paper` 取回，
  取回后**不要直接提交**，按指导书重写。
