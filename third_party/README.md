# 第三方代码：官方 RDSS

本仓库不复制官方实现到 `src/`，避免“看起来像自己写的”。RDSS 选样通过官方仓库生成索引后导入。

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
- 许可证：**提交前先确认官方仓库的 LICENSE**。若没有许可证，不要复制其代码，只通过子模块引用并在报告中说明。
- 修改内容：如修改了官方脚本，逐条记录文件与改动。

## 生成索引

1. 按官方 README 准备特征与数据。
2. 运行官方 GKHR / RDSS 选择脚本。
3. 把输出索引导出为 JSON：

```json
{
  "count": 250,
  "indices": [12, 45, 78]
}
```

4. 保存为 `results/indices/rdss_m250_seed<种子>.json`。
5. 运行 `python -m rdss.cli select --config configs/rdss_m250.yaml --seed <种子>` 校验数量与唯一性。
