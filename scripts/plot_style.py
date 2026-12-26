"""图表的统一视觉规范，对齐原论文（Shao et al., NeurIPS 2024）的图表语言。

原论文的约定（据其 Fig. 1、Fig. 2 与 Table 1）：
- 西文与数字用 Times 系列衬线体，数学式为 STIX，与 NeurIPS 正文一致；
- 图内说明文字用中文（宋体 SimSun），方法名等专有名词保留英文；
- 只用红、灰两族颜色，红色专指“本文方法 / 被选中的样本”，其余一律灰阶；
- 不画网格线，只保留左、下两条坐标轴；
- 子图标签 (a)(b)(c) 写在每个面板正上方，与简短方法名连写；
- 表格用三线表，最优加粗、次优加下划线。

尺寸约定：图宽固定为版心宽度（单栏 5.5 in，实测导出 5.3–5.5 in），插入时不缩放，
因此 rcParams 里的 8 pt 就是页面上的 8 pt。脚本按附录 D 的方式从仓库根目录直接运行
（`python scripts/plot_f1.py`），此时脚本所在目录已在 sys.path 上。

每个字符按候选列表回退到第一个含该字形的字体：西文走 Times New Roman，
中文字形走宋体（SimSun），二者均随 PDF 以 TrueType 子集嵌入。
"""

from __future__ import annotations

import matplotlib as mpl

# 原论文只用红、灰两族颜色：红色专指本文方法（RDSS），另两种方法走灰阶
RED = "#C0392B"
GREY_DARK = "#4D4D4D"
GREY_MID = "#8C8C8C"
GREY_LIGHT = "#C8C8C8"

METHOD_COLORS = {"random": GREY_MID, "kcenter": GREY_DARK, "rdss": RED}
METHOD_LABELS = {"random": "Random", "kcenter": "k-center", "rdss": "RDSS"}
PANEL_LETTERS = "abcdef"

# 预算用线型区分，避免与“颜色 = 方法”的约定打架
BUDGET_STYLES = {250: (0, (4, 1.6)), 1000: "solid"}


def apply() -> None:
    """套用统一的 rcParams，脚本主函数第一行调用。"""
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimSun", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.0,
            "grid.alpha": 0.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_title(index: int, label: str) -> str:
    """返回形如「(a) Random」的面板标题，复刻原论文的子图标注方式。

    括号用半角，与正文引用「图~7(a)」一致；面板文字可以是中文。
    """
    return f"({PANEL_LETTERS[index]}) {label}"
