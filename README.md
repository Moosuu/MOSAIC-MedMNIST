# MOSAIC — Mixture-of-Specialists Adapters for Unified 2D/3D Medical Image Classification

A clean-room, runnable reimplementation of

> **Bridging Heterogeneous Medical Datasets via Mixture-of-Specialists Adapters for
> Unified Medical Image Classification** — Shixing Huang, MICCAI 2026.
> Paper: <https://papers.miccai.org/miccai-2026/paper/0457_paper.pdf> ·
> Official code: <https://github.com/BurkeBelle/MOSAIC-MedMNIST>

The goal is one classifier that serves **all 18 MedMNIST datasets** (12 × 2D + 6 × 3D,
six imaging modalities) with a **single frozen ImageNet ViT-B/16** and only
**7.4M trainable parameters (7.9 %)**.

## 0. Status: implemented and run

| check | result |
|:--|:--|
| Parameter budget | **7.39M trainable / 93.19M total = 7.9 %** (paper 7.40M / 93.4M) — matches |
| Expert capacities | A 1.208M, B 1.798M, C 3.569M (paper 1.19 / 1.78 / 3.55) — matches |
| 2D + 3D in one model | yes, 196 and 512 tokens through the same frozen encoder |
| Real training (28px reconstruction) | 8 datasets, 6 rounds: **75.46 ACC / 83.65 AUC** (MOSAIC) vs 74.70 / 83.16 (joint) vs 73.96 / 79.21 (single-task) |
| Real training (official 224/64) | same 8 datasets / 6 rounds: **77.41 / 85.42** (MOSAIC) vs **78.70 / 85.18** (joint) — the paper's large gap does **not** appear at this horizon |
| **Full run: 18 datasets × 50 rounds (official 224/64, seed 42)** | **82.15 ACC / 90.96 AUC** exact; **83.61 ACC** with the paper's ±1 Retina metric (paper 84.16 / 89.63); 3D mean 74.26 vs paper 74.93; early-stopped at round 22 |
| Specialist decoupling (weights) | cos(A,B)=+0.032, cos(A,C)=+0.001, cos(B,C)=−0.004 — near-orthogonal, as claimed |

Full numbers, the schedule trap that flips the ranking, and an honest discussion of which
paper claims do and do not reproduce at reduced scale: **[RESULTS.md](RESULTS.md)**.

![scaled comparison](../runs/comparison_fair.png)

---

## 1. The idea in one picture

```
                 ┌──────────────── frozen ViT-B/16 (86M, ImageNet-21k) ───────────────┐
 2D 224×224 ──►  │  patch16 → 196 tokens                                              │
 3D  64³    ──►  │  patch8³ → 512 tokens   ┌─ x 12 transformer blocks ─┐              │
                 │                         │  x = x + MHSA(LN x)       │              │
                 │                         │      + MLP(LN x)          │              │
                 │                         │      + s·Up(ReLU(Down(LN x)))  ◄── MoS    │
                 │                         └───────────────────────────┘              │
                 └────────────────────────────────┬───────────────────────────────────┘
                                                  │ CLS
                       ┌──────────────────────────┼──────────────────────────┐
                    Head #1                    Head #2                    Head #18
                  (PathMNIST)                (DermaMNIST)              (SynapseMNIST3D)
```

The **MoS adapter** has three independent specialists, and every dataset is
*deterministically* routed to exactly one of them by imaging modality — no learned
gating (which is unstable on small medical datasets):

| Specialist | Modality | Datasets | Bottleneck |
|:--|:--|:--|--:|
| **A** Bio-Medical | RGB / microscopic texture | Path, Blood, Tissue, Derma, Retina | 64 |
| **B** Radiology | grayscale / macro geometry | Chest, Pneumonia, Breast, OCT, OrganA/C/S | 96 |
| **C** Volumetric | 3D voxel / spatial structure | the 6 `*MNIST3D` sets | 192 |

Training is **cyclic** (Ark+ style): each round walks through the datasets one by one,
while an **EMA teacher** provides a consistency anchor so that later tasks do not
overwrite earlier ones.

---

## 2. Quick start

```bash
# 1. environment (Python 3.10 + PyTorch with CUDA)
conda create -n mosaic python=3.10 -y && conda activate mosaic
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scikit-learn safetensors tqdm

# 2. data: 28px originals -> up-sampled memmapped tensors
pwsh tools/fetch.ps1 -Queue priority                     # 18 x npz from the HF mirror (resumable)
python tools/prepare_data.py --raw_dir ../data_28 \
       --out_dir ../data_prepared --size_2d 224 --size_3d 64

# 3. backbone weights (ImageNet-21k ViT-B/16)
python -c "from huggingface_hub import hf_hub_download as d; \
  print(d('timm/vit_base_patch16_224.augreg_in21k','model.safetensors',local_dir='../weights'))"

# 4. train
python train.py --technique mosaic --data_root ../data_prepared \
    --pretrained ../weights/vit_base_patch16_224_in21k.safetensors \
    --rounds 50 --out_dir runs/mosaic_seed42
```

A 30-second end-to-end check that needs no downloads at all:

```bash
python tools/make_dummy_data.py --out_dir ../data_dummy
python train.py --technique mosaic --datasets BloodMNIST BreastMNIST AdrenalMNIST3D \
    --data_root ../data_dummy --rounds 2 --max_batches_per_dataset 3 \
    --no_pretrained --out_dir runs/smoke
```

---

## 3. Techniques (`--technique`)

Every technique shares the same backbone, tokenizer, data pipeline and metrics, so
the numbers are directly comparable — this mirrors Tables 1–3 of the paper.

| `--technique` | Adapter | Training | Teacher | Role |
|:--|:--|:--|:--|:--|
| `mosaic` | MoS (3 experts) | cyclic | yes | **proposed method** |
| `mosaic_no_teacher` | MoS | cyclic | no | ablation |
| `mosaic_2expert` | MoS with C→B (d=96) | cyclic | yes | ablation (N=2) |
| `mosaic_unfrozen` | MoS | cyclic | yes | ablation (no freeze) |
| `no_adapter` | none | cyclic | yes | ablation ("w/o MoS") |
| `joint` | one shared adapter | mixed-batch joint | no | joint baseline |
| `lora_joint` | LoRA r=8 on Q,V | mixed-batch joint | no | PEFT baseline |
| `vpt_joint` | VPT-Deep, 10 prompts | mixed-batch joint | no | PEFT baseline |
| `single` | one shared adapter | one model per dataset | no | single-task upper reference |

Dataset selection: `--dataset_group {all,2d,3d,interleaved}`, `--scaled` (the 9-dataset
subset used for quick verification), or an explicit `--datasets A B C`.

---

## 4. What is reproduced, and where this implementation is *deliberately* different

**Reproduced faithfully**

* 2D tokenizer (patch 16 → 196 tokens) + learnable volumetric tokenizer
  (patch 8³ → 512 tokens), both projected into the same 768-d space.
* Parallel bottleneck adapters with `s = 0.1`, ReLU, zero-initialised up-projection
  (so the adapter is an exact identity branch at step 0), inserted in all 12 blocks.
* Explicit modality routing with asymmetric capacities 64 / 96 / 192.
* Frozen backbone; 3D tokenizer **is** trainable (it is counted in the paper's
  0.79M budget, and the code reproduces that number: 7.37M trainable / 93.2M total).
* Cyclic training with an EMA teacher and an MSE consistency loss on CLS features,
  `L = L_cls + 0.1 · L_consist`.
* Expert-selective EMA updates (`--ema_scope active`), so specialists do not
  contaminate each other.
* MedMNIST evaluation protocol (ACC; AUC as one-vs-rest macro, sigmoid for the
  multi-label ChestMNIST).

**Deliberate differences (all documented in code)**

| # | Official repo / paper | Here | Why |
|:--|:--|:--|:--|
| 1 | `PatchEmbed` applies an extra `LayerNorm` with *random* weights after the conv projection | no extra LayerNorm | that LN is absent from the pretrained ViT and would destroy the ImageNet features it never loads weights for |
| 2 | `freeze_backbone()` freezes the 3D tokenizer too (so trainable ≈ 6.6M, contradicting the paper's 7.40M) | 3D tokenizer + 3D pos-embed stay trainable (`--no_3d_tokenizer` to opt out) | matches the paper's parameter table |
| 3 | 2D augmentation applied *after* ImageNet normalisation (rotate fills with 0 = mid-grey) | flip/rotate before normalisation, batched on GPU | correct fill value and ~3x faster |
| 4 | `labels.squeeze()` (breaks on batch size 1) | explicit `reshape(-1)[0]` per-sample label extraction | correctness |
| 5 | RetinaMNIST scored with ±1 tolerance | exact-match ACC as the primary metric, `acc_tol1` reported separately | MedMNIST's official retinamnist metric is exact match; ±1 inflates it by ~25 points |
| 6 | Data loaded from compressed `.npz` per worker | one-time conversion to memmapped `uint8 .npy` | on Windows every worker would otherwise decompress its own >1 GB copy |
| 7 | Google `ViT-B_16.npz` (storage.googleapis.com) | timm `augreg_in21k` `model.safetensors` via the HF mirror; the JAX `.npz` loader is also implemented | the Google bucket is unreachable on many networks |

### Data-resolution note

The official 224×224 / 64³ archives total **29 GB on Zenodo**, which is throttled to
~20 kB/s per connection on the network used here, so `tools/prepare_data.py` starts from
the **28×28 originals** (673 MB) and up-samples locally (bicubic / trilinear). The
architecture, token counts and recipe are untouched, **but the information content is that
of the 28px variants**: measured against the official archives, the reconstruction keeps
80–91 % of the variance but only **31 % of the high-frequency energy in 3D and 9 % in 2D**.
A controlled A/B (same architecture/seed/recipe, only the data differs) puts the cost at
**+1.3 to +2.0 accuracy points**, and it multiplies the seed variance of small datasets by
~7× (`RESULTS.md` §6). `tools/fetch_official.ps1` downloads the real archives in parallel
segments with MD5 verification when the link allows it.

MedMNIST+ renders each dataset from its *native* source resolution (PathMNIST is native
224, DermaMNIST 600×450, ChestMNIST 1 024²…), with two exceptions where this pipeline is
exact: **TissueMNIST** (official 224 is a 32×32 up-sample) and **NoduleMNIST3D**
(official 64³ is a 28³ up-sample). For a paper-grade reproduction use the real
`size=224` / `size=64` archives — `tools/extract_official.py` converts them into the
training layout unchanged.

---

## 5. Layout

```
mosaic/
├── mosaic/                  # importable package
│   ├── config.py            # 18 datasets + routing table + bottlenecks
│   ├── data.py              # memmapped MedMNIST, 2D/3D augmentation, batching
│   ├── adapters.py          # bottleneck adapter, MoS, shared, LoRA, VPT
│   ├── vit.py               # ViT-B/16 + unified 2D/3D tokenizer + weight loading
│   ├── model.py             # MosaicModel, EMA teacher, param accounting
│   └── engine.py            # metrics, evaluation, cyclic + joint trainer
├── train.py                 # training CLI (all techniques)
├── test.py                  # checkpoint evaluation
├── analyze.py               # CKA + weight-space analysis (paper Sec. 3)
├── tools/
│   ├── download_medmnist.ps1
│   ├── prepare_data.py      # npz -> memmapped npy (up-sampling)
│   └── make_dummy_data.py   # synthetic data for smoke tests
└── README.md
```

---

## 6. Practical notes

* **GPU memory**: a ViT-B/16 forward on 32 × 224² images at bf16 fits comfortably in
  8 GB; 3D batches (32 × 64³ → 512 tokens) are the heavier case, lower
  `--batch_size` to 16 on small cards.
* **Speed**: `--amp` enables bf16 autocast (~1.7× faster on Ampere), `--fast` disables
  deterministic cuDNN kernels. Measured on an RTX 3080: ≈ 0.12 s per step (2D, batch 32),
  ≈ 3 min per round on the 8-dataset subset, and **≈ 30 min per round on all 18 datasets**
  — roughly 25–30 h per seed for the full 50-round paper setting. Use `--scaled` while
  developing.
* **Reproducibility**: seeds control init, batch order, augmentation and the joint-batch
  interleaving; `runs/<name>/summary.json` and `history.json` record every round.
