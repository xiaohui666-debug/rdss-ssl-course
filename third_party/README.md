# 第三方代码：官方 RDSS

本仓库不复制官方实现到 `src/`，避免“看起来像自己写的”。RDSS 选样由
`src/rdss/selectors.py` 的 `select_rdss` 分块实现，官方代码仅作为算法参考与对拍对象。

## 引入方式

```bash
git submodule add https://github.com/YanhuiAILab/RDSS third_party/RDSS
cd third_party/RDSS
git checkout <与论文对应的 commit>
cd ../..
git add .gitmodules third_party/RDSS
git commit -m "chore(third_party): pin RDSS at <commit>"
```

## 必须记录

- 官方仓库地址与锁定 commit。
- 许可证：已确认官方仓库为 **Apache-2.0**（`LICENSE`，11357 字节），引用时保留声明。
- 修改内容：如修改了官方脚本，逐条记录文件与改动。

## 生成索引

RDSS 索引由本仓库生成，无需运行官方脚本：

```bash
python -m rdss.cli select --config configs/rdss_m250.yaml --seed 0
```

输出写入 `results/indices/rdss_m250_seed<种子>.json`。算法与官方 `khsample`
的一致性由 `tests/test_selectors.py::test_rdss_matches_official_khsample_logic`
在小规模上做逐位对拍。
