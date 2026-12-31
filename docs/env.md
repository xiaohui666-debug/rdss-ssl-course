# 容器环境记录

> 实测时间：2026-12-01
> 主机：`172.26.x.x:<port>`（完整地址见课程平台，仅保留在本地记录，不入库）
> 系统：Ubuntu 24.04.1 LTS

## 1. 硬件与系统

| 项目 | 实测值 |
| --- | --- |
| GPU | 1 × NVIDIA GeForce RTX 3090，24576 MiB |
| GPU 隔离 | HAMI-core vGPU |
| CPU | 4 核 |
| 内存 | 24 GB |
| 系统盘 `/` | 300 GB（实例销毁即丢失，只放临时文件） |
| 数据盘 `/data` | 300 GB 网络盘（持久化） |
| 系统 CUDA | 12.8（`/usr/local/cuda`，不在 PATH 中） |

## 2. Python 与依赖

| 项目 | 版本 |
| --- | --- |
| conda 环境 | `<conda-env>`（容器内 conda 环境目录，完整路径不入库） |
| Python | 3.10.22 |
| torch | 2.14.1+cu130 |
| torchvision | 0.29.2 |
| transformers | 5.20.2 |
| numpy | 2.2.6 |
| Pillow | 12.3.0 |

安装方式：`pip install -e ".[dev,train]"`，pip 源使用阿里云镜像。

完整依赖清单见仓库根目录 **`requirements-lock.txt`**：那是 2026-12-08 在训练容器上
`pip freeze` 的原样输出（全部 67 个包 + 版本），并记录了复现步骤；上表只列关键包。

> 偏离说明：系统 CUDA 为 12.8，实际安装的 torch 为 cu130（CUDA 13 运行时）。
> 驱动版本 580.105.08 满足 CUDA 13 的要求，已实测卷积前向/反向、`Resize` 与
> 特征抽取全部正常。该偏离需同步记录到 `docs/course_deviations.md`。

## 3. 显存配额与训练峰值

HAMI 配额实测：依次分配 2/4/8/12/16/20 GB 均成功，未触发 OOM，HAMI-core 未对单进程施加额外限制。

训练峰值由训练器自己记录：`run_fixmatch` 在 GPU 上训练开始前调用
`torch.cuda.reset_peak_memory_stats`，训练结束后把
`torch.cuda.max_memory_allocated` 换算成 MiB 写入运行记录的
`peak_memory_mb` 字段，与 `train_seconds`、`selection_seconds` 一并落盘。
主矩阵的 32 组运行早于该字段加入，因此没有历史值；要补齐某组的峰值，
在容器内用同一配置重跑该组即可，命令与记录位置见 `README.md`「复现记录」。

GPU 原始信息由 `nvidia-smi` 采集，第 1 节表格即由其整理；原始输出于 2026-12-28 在
训练容器内补采并归档为 **`docs/nvidia-smi.txt`**（2026-12-01 建环境时只整理了表格，
未保留原始文本；补采时驱动、GPU 型号与显存均与第 1 节记录一致，文件头标注了补采日期）。

## 4. 网络与镜像

| 目标 | 状态 | 处理方式 |
| --- | --- | --- |
| `pypi.org` | 不可用 | 使用 `mirrors.aliyun.com/pypi` |
| `huggingface.co` | 不可用 | 设置 `HF_ENDPOINT=https://hf-mirror.com` |
| `github.com` | 不可用 | 读操作走 `ghproxy.net` / `gh-proxy.com`；推送在本地完成 |
| `cs.toronto.edu` | 不可用 | CIFAR-10 改从 `dataset.bj.bcebos.com` 镜像下载 |

## 5. 已生成产物

| 产物 | 说明 |
| --- | --- |
| `data/raw/cifar-10-python.tar.gz` | 170498071 字节，MD5 `c58f30108f718f92721af3b95e74349a`，与官方一致 |
| `data/features/cifar10_clip_vit_b32.npy` | `(50000, 768)` float32，147 MB，CLIP ViT-B/32 `pooler_output` |
| `data/features/cifar10_clip_vit_b32.json` | 特征元数据 sidecar |
| `results/indices/random_m250_seed0.json` | 250 条，选样耗时 0.009 s |
| `results/indices/kcenter_m250_seed0.json` | 250 条，选样耗时 13.3311 s |

特征抽取：50000 张，batch_size 256，GPU，约 6 分 6 秒（20:56:40 → 21:02:46）。

## 6. 已知限制

- 容器内无法推送 GitHub，代码与索引通过 `scp` 或 `git bundle` 带回本地提交。
- 容器为浅克隆，同步使用 `git fetch --depth 1 origin main && git reset --hard FETCH_HEAD`。
- 仓库历史中曾出现 remote URL 混入反引号导致 500，配置后需检查 `git remote -v`。
