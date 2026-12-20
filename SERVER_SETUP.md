# 服务器部署（Linux / 8×GPU）

本说明用于把代码和数据搬到 Linux 服务器上复现完整实验（18 数据集 × 50 轮）。

## 0. 包内容

```
MOSAIC-server/
├── README.md / RESULTS.md        # 方法与已有结果
├── SERVER_SETUP.md               # 本文件
├── mosaic/                       # 核心包（约 1 MB）
├── train.py / test.py / analyze.py
├── tools/                        # 数据下载、转换、自检、对比
├── scripts/                      # 运行脚本（.sh 用于 Linux，.ps1 用于 Windows）
├── weights/
│   └── vit_base_patch16_224_in21k.safetensors   # ViT-B/16 ImageNet-21k，391 MB
└── data_official_raw/            # 18 个官方 npz，29.3 GB（可选，也可在服务器上下载）
```

## 1. 环境要求

| 项目 | 要求 |
|:--|:--|
| Python | 3.10+ |
| PyTorch | 2.x，带 CUDA（实测 2.4.1+cu124 / 2.6.0+cu126） |
| 依赖 | `numpy`、`scikit-learn`（AUC）、`safetensors`（权重） |
| GPU | 每路训练约 6–8 GB 显存；A100/3090/4090 均可 |
| 磁盘 | 转换后数据约 **102 GB**，另加原始 npz 29 GB |
| 内存 | 转换 PathMNIST 时约需 16 GB 空闲内存 |

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy scikit-learn safetensors
```

> 不需要 `torchvision`、`timm`、`medmnist`：增强是纯 torch，权重从本地 `.safetensors` 读取。

## 2. 放好代码和数据

```bash
cd MOSAIC-server
# 权重应在 weights/ 下；若单独上传，解压到这里
ls weights/vit_base_patch16_224_in21k.safetensors

# 数据：若上传了 data_official_raw/ 直接转换；否则先在服务器上下载（见 2b）
python tools/extract_official.py --raw_dir data_official_raw --out_dir data_official --datasets all
# 输出 18 个目录，每个含 train/val/test 的 uint8 .npy（memmap 用）
```

**2b. 服务器上直接下载（可选，不用上传 29 GB）**

```bash
# 12 路并行分片 + MD5 校验；单连接被限速 30 kB/s，多连接可叠加到 ~150 kB/s
python tools/fetch_official.py --dest data_official_raw --set all --connections 12
```

下载脚本是跨平台的（仅标准库），会识别 Zenodo 的 16 kB HTML 限流页、断点续传分片、最后校验 MD5。

## 3. 自检

```bash
python tools/check_full_setup.py --data_root data_official
```

应输出 `datasets: 18  train samples / round: 525138` 和
`trainable 7.451M / total 93.25M = 8.0%`（论文 7.40M / 93.4M / 7.9%）。

## 4. 跑 seed 456

```bash
# 单卡
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_seed.sh 456
```

等价于：

```bash
python train.py --technique mosaic --dataset_group all --rounds 50 --seed 456 \
  --amp --batch_size 32 --batch_size_3d 8 --log_every 500 \
  --data_root data_official \
  --pretrained weights/vit_base_patch16_224_in21k.safetensors \
  --out_dir runs/full_seed456 --device cuda:0
```

预计 40–45 小时（seed 42 实测 43.7 h，第 22 轮早停）。

## 5. 8 卡怎么用

代码是**单卡训练**（没有 DDP）。8 张卡最有效的用法是**并行跑多路独立实验**，每张卡一路：

```bash
# 同时跑三个种子，得到论文要求的 mean ± std
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_seed.sh 42  > logs/seed42.log  2>&1 &
CUDA_VISIBLE_DEVICES=1 bash scripts/run_full_seed.sh 123 > logs/seed123.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 bash scripts/run_full_seed.sh 456 > logs/seed456.log 2>&1 &
wait
```

- 每路约 6–8 GB 显存、单进程；8 卡可同时跑 8 个种子/消融
- 每路独立写 `runs/full_seed<N>/`，互不干扰
- 调度器（Slurm）下把 `--device cuda:0` 或 `CUDA_VISIBLE_DEVICES` 交给调度器即可
- 同一 seed 想用多卡加速需要 DDP，本仓库未实现；数据并行收益也有限（可训练参数仅 7.4M）

## 6. 中途查看进度

```bash
tail -f runs/full_seed456/log.jsonl      # 每轮：train loss、val per-task ACC
tail -f logs/seed456.log                 # 每 500 步的 loss
cat runs/full_seed456/summary.json       # 结束后：test 每数据集 ACC/AUC
```

早停（patience 5）会自动触发；`best.pt` 保存在最佳轮。

## 7. 结束后的对比

```bash
python tools/compare_full_run.py --run runs/full_seed456
```

（`compare_full_run.py` 默认读 `../runs/full_seed42`，传 `--run` 指定新目录即可。）

## 8. 注意事项

- 数据目录必须叫 `data_official`（或在命令里用 `--data_root` 指定）；内部按
  `data_official/<medmnist_name>/{train,val,test}_{images,labels}.npy` 组织
- 不要提交 `data_*`、`weights/`、`runs/` 到 git（`.gitignore` 已排除）
- `--amp` 使用 bf16 autocast，Ampere 及更新架构可用；更老的卡去掉 `--amp`（会慢约 1.7×）
- 类别数、任务类型、专家路由表都在 `mosaic/config.py`，改路由只需改 `EXPERT_ROUTING`
