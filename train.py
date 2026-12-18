#!/usr/bin/env python3
"""MOSAIC training entry point.

Techniques (``--technique``), all sharing the same frozen ViT-B/16 backbone,
data pipeline and evaluation protocol:

    mosaic             MoS adapters (A/B/C) + cyclic training + EMA teacher  [paper]
    mosaic_no_teacher  same, without the teacher consistency branch         [ablation]
    mosaic_2expert     3D merged into the radiology specialist (N=2)         [ablation]
    mosaic_unfrozen    backbone unfrozen                                    [ablation]
    no_adapter         cyclic training without any adapter                  [ablation]
    joint              one shared adapter, naive mixed-batch training       [baseline]
    lora_joint         LoRA on Q/V, joint training                          [baseline]
    vpt_joint          VPT-Deep prompts, joint training                     [baseline]
    single             one independent model per dataset                    [baseline]

Examples
--------
    # full MOSAIC run on all 18 datasets (paper setting)
    python train.py --technique mosaic --data_root D:/test-medical/data_prepared \
        --pretrained D:/test-medical/weights/vit_base_patch16_224_in21k.safetensors

    # reduced but real run (9 datasets, 12 rounds) for a quick verification
    python train.py --technique mosaic --datasets DermaMNIST BloodMNIST RetinaMNIST \
        BreastMNIST PneumoniaMNIST OrganCMNIST AdrenalMNIST3D VesselMNIST3D \
        FractureMNIST3D --rounds 12 --output_dir runs/mosaic_scaled
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mosaic.config import (  # noqa: E402
    ALL_DATASETS,
    DATASETS_2D,
    DATASETS_3D,
    INTERLEAVED_DATASETS,
    get_spec,
)
from mosaic.data import DataRegistry  # noqa: E402
from mosaic.engine import (  # noqa: E402
    TrainConfig,
    Trainer,
    aggregate,
    format_table,
)
from mosaic.model import (  # noqa: E402
    build_model,
    build_teacher,
    count_parameters,
    load_pretrained,
)

# ---------------------------------------------------------------------------
# Technique presets (paper Tables 1-3)
# ---------------------------------------------------------------------------
PRESETS: Dict[str, dict] = {
    "mosaic": dict(adapter="mos", mode="cyclic", teacher=True, rounds=50,
                   lr=1e-4, ema_momentum=0.9, ema_momentum_3d=0.95,
                   warmup_rounds=5, patience=5, freeze=True),
    "mosaic_no_teacher": dict(adapter="mos", mode="cyclic", teacher=False, rounds=50,
                              lr=1e-4, warmup_rounds=5, patience=5, freeze=True),
    "mosaic_2expert": dict(adapter="mos", mode="cyclic", teacher=True, rounds=50,
                           lr=1e-4, ema_momentum=0.9, ema_momentum_3d=0.95,
                           warmup_rounds=5, patience=5, freeze=True,
                           bottlenecks={"A": 64, "B": 96, "C": 96}),
    "mosaic_unfrozen": dict(adapter="mos", mode="cyclic", teacher=True, rounds=50,
                            lr=1e-4, ema_momentum=0.9, ema_momentum_3d=0.95,
                            warmup_rounds=5, patience=5, freeze=False),
    "no_adapter": dict(adapter="none", mode="cyclic", teacher=True, rounds=72,
                       lr=1e-4, ema_momentum=0.9, ema_momentum_3d=0.95,
                       warmup_rounds=5, patience=5, freeze=True),
    "joint": dict(adapter="shared", mode="joint", teacher=False, rounds=72,
                  lr=1e-4, warmup_rounds=5, patience=5, freeze=True),
    "lora_joint": dict(adapter="lora", mode="joint", teacher=False, rounds=72,
                       lr=1e-4, warmup_rounds=5, patience=5, freeze=True),
    "vpt_joint": dict(adapter="vpt", mode="joint", teacher=False, rounds=72,
                      lr=1e-4, warmup_rounds=5, patience=5, freeze=True),
    "single": dict(adapter="shared", mode="joint", teacher=False, rounds=20,
                   lr=1e-3, warmup_rounds=2, patience=10, freeze=True),
}

DATASET_GROUPS = {
    "all": ALL_DATASETS,
    "2d": DATASETS_2D,
    "3d": DATASETS_3D,
    "interleaved": INTERLEAVED_DATASETS,
}

# 9-dataset subset used for the scaled verification run: three per specialist.
SCALED_SUBSET = [
    "DermaMNIST", "BloodMNIST", "RetinaMNIST",
    "BreastMNIST", "PneumoniaMNIST",
    "AdrenalMNIST3D", "VesselMNIST3D", "FractureMNIST3D",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MOSAIC training")
    p.add_argument("--technique", default="mosaic", choices=sorted(PRESETS))
    p.add_argument("--data_root", default=str(Path(__file__).resolve().parent.parent / "data_prepared"))
    p.add_argument("--datasets", nargs="+", default=None,
                   help="explicit dataset names (overrides --dataset_group)")
    p.add_argument("--dataset_group", default="all", choices=sorted(DATASET_GROUPS))
    p.add_argument("--scaled", action="store_true", help="use the 9-dataset scaled subset")
    p.add_argument("--out_dir", "--output_dir", dest="out_dir", default="runs/mosaic")
    p.add_argument("--pretrained", default=None,
                   help="local .safetensors/.npz ViT-B/16 checkpoint, or a timm model name")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--warmup_rounds", type=int, default=None)
    p.add_argument("--consist_weight", type=float, default=None)
    p.add_argument("--ema_momentum", type=float, default=None)
    p.add_argument("--ema_momentum_3d", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--save_every", type=int, default=None)
    p.add_argument("--max_batches_per_dataset", type=int, default=None)
    p.add_argument("--max_hours", type=float, default=None)
    p.add_argument("--amp", action="store_true", help="bf16 autocast (Ampere+)")
    p.add_argument("--fast", action="store_true", help="disable deterministic kernels")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--vpt_tokens", type=int, default=10)
    p.add_argument("--adapter_scale", type=float, default=0.1)
    p.add_argument("--shared_bottleneck", type=int, default=64)
    p.add_argument("--img_size_2d", type=int, default=224)
    p.add_argument("--img_size_3d", type=int, default=64)
    p.add_argument("--no_3d_tokenizer", action="store_true",
                   help="freeze the 3D tokenizer (deviation from the paper's 0.79M budget)")
    p.add_argument("--batch_size_3d", type=int, default=8,
                   help="3D volumes need a much smaller batch (512 tokens, quadratic attention)")
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size_3d", type=int, default=16)
    args = p.parse_args()

    preset = PRESETS[args.technique]
    for key, value in preset.items():
        if key == "bottlenecks":
            continue
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    # defaults for knobs not in the preset
    args.bottlenecks = preset.get("bottlenecks")
    if args.rounds is None:
        args.rounds = 50
    if args.batch_size is None:
        args.batch_size = 32
    if args.weight_decay is None:
        args.weight_decay = 0.01
    if args.consist_weight is None:
        args.consist_weight = 0.1
    if args.ema_momentum is None:
        args.ema_momentum = 0.9
    if args.ema_momentum_3d is None:
        args.ema_momentum_3d = 0.95
    if args.patience is None:
        args.patience = 5
    if args.eval_every is None:
        args.eval_every = 1
    if args.save_every is None:
        args.save_every = 10
    return args


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_datasets(args) -> List[str]:
    if args.datasets:
        return list(args.datasets)
    if args.scaled:
        return list(SCALED_SUBSET)
    return list(DATASET_GROUPS[args.dataset_group])


def model_kwargs(args) -> dict:
    return dict(
        adapter_kind=args.adapter,
        bottlenecks=args.bottlenecks,
        adapter_scale=args.adapter_scale,
        shared_bottleneck=args.shared_bottleneck,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        vpt_tokens=args.vpt_tokens,
        img_size_2d=args.img_size_2d,
        img_size_3d=args.img_size_3d,
    )


def print_param_report(model, total: int, trainable: int) -> None:
    report = model.param_report()
    print(f"\nParameters: {total / 1e6:.2f}M total, {trainable / 1e6:.2f}M trainable "
          f"({100 * trainable / total:.1f}%)")
    for key, value in sorted(report.items()):
        if key == "TOTAL":
            continue
        print(f"  {key:<16s} {value / 1e6:8.3f}M")
    print(f"  {'TRAINABLE':<16s} {report['TOTAL'] / 1e6:8.3f}M")


def run_single(args, names: List[str], registry: DataRegistry, device) -> dict:
    """One independent model per dataset (single-task upper-reference)."""
    results = {}
    for name in names:
        out = Path(args.out_dir) / name
        print(f"\n{'#' * 72}\n# single-task: {name}\n{'#' * 72}")
        model = build_model([name], model_kwargs(args))
        if args.pretrained and not args.no_pretrained:
            load_pretrained(model, args.pretrained)
        if args.freeze:
            model.freeze_backbone(train_3d_tokenizer=not args.no_3d_tokenizer)
        total, trainable = count_parameters(model)
        print_param_report(model, total, trainable)
        cfg = TrainConfig(mode="joint", rounds=args.rounds, batch_size=args.batch_size,
                          batch_size_3d=args.batch_size_3d,
                          lr=args.lr, weight_decay=args.weight_decay,
                          warmup_rounds=args.warmup_rounds, use_teacher=False,
                          amp=args.amp, patience=args.patience,
                          eval_every=args.eval_every, save_every=args.save_every,
                          deterministic=not args.fast,
                          max_batches_per_dataset=args.max_batches_per_dataset,
                          eval_batch_size=args.eval_batch_size,
                          eval_batch_size_3d=args.eval_batch_size_3d,
                          log_every=args.log_every)
        trainer = Trainer(model, None, registry, [name], cfg, device, out,
                          seed=args.seed, arch=model_kwargs(args))
        results[name] = trainer.fit()
        del model, trainer
        torch.cuda.empty_cache()

    per_task = {n: results[n]["test"]["per_task"][n] for n in names}
    summary = aggregate(per_task, names)
    print(format_table(summary, names, "=== single-task summary ==="))
    payload = {"technique": "single", "per_task": per_task,
               "mean_acc": summary["mean_acc"], "mean_auc": summary["mean_auc"]}
    for k in ("mean_acc_2d", "mean_acc_3d"):
        if k in summary:
            payload[k] = summary[k]
    with open(Path(args.out_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed, deterministic=not args.fast)
    names = resolve_datasets(args)
    for n in names:
        get_spec(n)  # validate early

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"technique={args.technique} adapter={args.adapter} mode={args.mode} "
          f"teacher={args.teacher} freeze={args.freeze} device={device}")
    print(f"datasets ({len(names)}): {names}")

    registry = DataRegistry(names, args.data_root)
    for name, kind, ntr, nva, nte in registry.summary():
        print(f"  {name:<16s} {kind} train={ntr:>6d} val={nva:>5d} test={nte:>5d}")

    if args.technique == "single":
        run_single(args, names, registry, device)
        return

    model = build_model(names, model_kwargs(args))
    if args.pretrained and not args.no_pretrained:
        load_pretrained(model, args.pretrained)
    elif not args.no_pretrained:
        print("[warn] no --pretrained given: using random init for the backbone")
    if args.freeze:
        model.freeze_backbone(train_3d_tokenizer=not args.no_3d_tokenizer)
    else:
        model.unfreeze_all()
    total, trainable = count_parameters(model)
    print_param_report(model, total, trainable)

    teacher = build_teacher(model) if args.teacher else None

    cfg = TrainConfig(
        mode=args.mode, rounds=args.rounds, batch_size=args.batch_size,
        batch_size_3d=args.batch_size_3d, lr=args.lr,
        weight_decay=args.weight_decay, warmup_rounds=args.warmup_rounds,
        consist_weight=args.consist_weight, ema_momentum=args.ema_momentum,
        ema_momentum_3d=args.ema_momentum_3d, use_teacher=bool(args.teacher),
        amp=args.amp, max_batches_per_dataset=args.max_batches_per_dataset,
        eval_every=args.eval_every, save_every=args.save_every,
        patience=args.patience, deterministic=not args.fast,
        max_hours=args.max_hours, log_every=args.log_every,
        eval_batch_size=args.eval_batch_size,
        eval_batch_size_3d=args.eval_batch_size_3d,
    )
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    trainer = Trainer(model, teacher, registry, names, cfg, device, out_dir,
                      seed=args.seed, arch=model_kwargs(args))
    trainer.fit()


if __name__ == "__main__":
    main()
