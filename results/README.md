# results 目录

```text
results/
├── indices/     # 选样索引 JSON，必须提交，便于审查是否更换未标注池
├── runs/        # 每次训练的 metrics.json，提交；模型权重不入库
├── summary.csv  # 由 scripts/summarize.py 生成
└── summary.md   # 由 scripts/summarize.py 生成
```

约定：

- 索引文件名固定为 `<method>_m<budget>_seed<选择种子>.json`，文件内记录 `selection_seconds`。
- `runs/<实验名>_sel<选择种子>_trn<训练种子>/metrics.json` 必须包含 git commit、完整命令、测试准确率、Macro-F1、选样耗时与训练耗时。
- 汇总表只能由脚本生成，不允许手工抄写均值。
- `figures/*.png` 由 `scripts/toy_check.py` 等脚本生成，可随时重跑复现；不要手工替换图片。
- `*.pt`、`*.npy` 等大文件已在 `.gitignore` 中排除。
