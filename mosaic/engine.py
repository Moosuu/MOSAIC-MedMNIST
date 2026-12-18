"""Evaluation metrics and the Ark+-style cyclic trainer."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import get_spec
from .data import DataRegistry, epoch_batches, preprocess
from .model import EMAModel, MosaicModel


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    try:
        if scores.ndim == 1:
            return float(roc_auc_score(labels, scores))
        aucs = []
        for i in range(scores.shape[1]):
            col = labels[:, i] if labels.ndim > 1 else (labels == i).astype(int)
            if len(np.unique(col)) > 1:
                aucs.append(roc_auc_score(col, scores[:, i]))
        return float(np.mean(aucs)) if aucs else float("nan")
    except ValueError:
        return float("nan")


def compute_metrics(logits: np.ndarray, labels: np.ndarray, spec) -> Dict[str, float]:
    """ACC / AUC for one task, following the MedMNIST evaluation protocol."""
    out: Dict[str, float] = {}
    if spec.is_multilabel:
        probs = 1.0 / (1.0 + np.exp(-logits))
        pred = (probs > 0.5).astype(int)
        out["acc"] = float((pred == labels.astype(int)).mean())
        out["auc"] = _auc(labels.astype(int), probs)
    else:
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = logits.argmax(1)
        labels_int = labels.astype(int)
        out["acc"] = float((pred == labels_int).mean())
        if spec.is_ordinal:
            # MedMNIST's official retina metric is exact-match accuracy; the
            # +/-1 tolerant variant is reported separately for transparency.
            out["acc_tol1"] = float((np.abs(pred - labels_int) <= 1).mean())
            out["auc"] = _auc(labels_int, probs)
        elif spec.num_classes == 2:
            out["auc"] = _auc(labels_int, probs[:, 1])
        else:
            out["auc"] = _auc(labels_int, probs)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_task(model: nn.Module, registry: DataRegistry, name: str, split: str,
                  device: torch.device, batch_size: int = 64,
                  max_batches: Optional[int] = None) -> Dict[str, float]:
    task = registry.task(name)
    spec = task.spec
    # Unwrap the EMA teacher so both model wrappers expose backbone/heads.
    net = model.module if hasattr(model, "module") else model
    net.eval()
    task_id = net.dataset_names.index(name)
    gen = torch.Generator().manual_seed(12345)
    logits_all, labels_all = [], []
    batches = epoch_batches(task.num_samples(split), batch_size, gen,
                            drop_last=False, shuffle=False)
    if max_batches is not None:
        batches = batches[:max_batches]
    for idx in batches:
        x_raw, y = task.fetch(split, idx)
        x = preprocess(x_raw, spec, device, train=False)
        feats = net.backbone(x, expert_id=spec.expert)
        logits = net.heads[task_id](feats)
        logits_all.append(logits.float().cpu().numpy())
        labels_all.append(y.cpu().numpy())
    return compute_metrics(np.concatenate(logits_all), np.concatenate(labels_all), spec)


@torch.no_grad()
def evaluate_datasets(model: nn.Module, registry: DataRegistry, names: Sequence[str],
                      split: str = "val", device: torch.device = torch.device("cpu"),
                      batch_size: int = 64, max_batches: Optional[int] = None,
                      batch_size_3d: Optional[int] = None) -> Dict:
    per_task: Dict[str, Dict[str, float]] = {}
    for name in names:
        bs = batch_size
        if batch_size_3d is not None and get_spec(name).is_3d:
            bs = batch_size_3d
        per_task[name] = evaluate_task(model, registry, name, split, device,
                                       bs, max_batches)
    return aggregate(per_task, names)


def aggregate(per_task: Dict[str, Dict[str, float]], names: Sequence[str]) -> Dict:
    accs = [per_task[n]["acc"] for n in names]
    aucs = [per_task[n]["auc"] for n in names if not math.isnan(per_task[n]["auc"])]
    out = {
        "per_task": per_task,
        "mean_acc": float(np.mean(accs)),
        "mean_auc": float(np.mean(aucs)) if aucs else float("nan"),
    }
    for tag, want_3d in (("2d", False), ("3d", True)):
        sel = [per_task[n]["acc"] for n in names if get_spec(n).is_3d == want_3d]
        if sel:
            out[f"mean_acc_{tag}"] = float(np.mean(sel))
    return out


def format_table(results: Dict, names: Sequence[str], title: str = "Results") -> str:
    lines = [f"\n{title}", "-" * 64,
             f"{'dataset':<18}{'expert':>7}{'ACC %':>10}{'AUC %':>10}"]
    lines.append("-" * 64)
    for n in names:
        r = results["per_task"][n]
        spec = get_spec(n)
        auc = r["auc"] * 100 if not math.isnan(r["auc"]) else float("nan")
        lines.append(f"{n:<18}{spec.expert:>7}{r['acc'] * 100:>10.2f}{auc:>10.2f}")
    lines.append("-" * 64)
    lines.append(f"{'mean':<18}{'':>7}{results['mean_acc'] * 100:>10.2f}"
                 f"{results['mean_auc'] * 100:>10.2f}")
    if "mean_acc_2d" in results:
        lines.append(f"{'mean 2D':<18}{'':>7}{results['mean_acc_2d'] * 100:>10.2f}")
    if "mean_acc_3d" in results:
        lines.append(f"{'mean 3D':<18}{'':>7}{results['mean_acc_3d'] * 100:>10.2f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    mode: str = "cyclic"                 # cyclic | joint
    rounds: int = 50
    batch_size: int = 32
    # A 3D volume produces 512 tokens (vs 196 for 2D) and attention is quadratic
    # in the token count, so 3D needs a far smaller batch to fit in GPU memory.
    batch_size_3d: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_rounds: int = 5
    consist_weight: float = 0.1
    ema_momentum: float = 0.9
    ema_momentum_3d: float = 0.95
    ema_scope: str = "active"            # active | all
    use_teacher: bool = True
    max_grad_norm: float = 1.0
    amp: bool = False
    max_batches_per_dataset: Optional[int] = None
    eval_every: int = 1
    save_every: int = 10
    patience: int = 5
    min_delta: float = 0.001
    eval_batch_size: int = 64
    eval_batch_size_3d: int = 16
    deterministic: bool = True
    max_hours: Optional[float] = None
    log_every: int = 50

    def batch_for(self, is_3d: bool) -> int:
        return self.batch_size_3d if is_3d else self.batch_size

    def eval_batch_for(self, is_3d: bool) -> int:
        return self.eval_batch_size_3d if is_3d else self.eval_batch_size


class Trainer:
    """Cyclic (MOSAIC) and joint (baseline) training loops.

    Cyclic: every round walks through the datasets in order and updates the
    active specialist, the shared backbone is frozen, an EMA teacher anchors the
    representation through a consistency loss.

    Joint: one round is a single pass over the *union* of the datasets with
    batches randomly interleaved -- the naive multi-dataset baseline that
    exhibits cross-modal interference.
    """

    def __init__(
        self,
        student: MosaicModel,
        teacher: Optional[EMAModel],
        registry: DataRegistry,
        names: Sequence[str],
        cfg: TrainConfig,
        device: torch.device,
        output_dir: str | Path,
        seed: int = 42,
        arch: Optional[Dict] = None,
    ) -> None:
        self.student = student.to(device)
        self.teacher = teacher
        if teacher is not None:
            teacher.to(device)
        self.registry = registry
        self.names = list(names)
        self.cfg = cfg
        self.device = device
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.arch = dict(arch or {})

        self.optimizer = torch.optim.AdamW(
            student.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = self._make_scheduler()
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()

        self.global_step = 0
        self.best_acc = 0.0
        self.best_round = -1
        self.history: List[Dict] = []
        self._log_path = self.out / "log.jsonl"

    # -- setup --------------------------------------------------------------
    def _make_scheduler(self):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warm = max(0, self.cfg.warmup_rounds)
        if warm >= self.cfg.rounds:
            warm = 0
        cosine_rounds = max(1, self.cfg.rounds - warm)
        if warm > 0:
            return SequentialLR(
                self.optimizer,
                [LinearLR(self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=warm),
                 CosineAnnealingLR(self.optimizer, T_max=cosine_rounds, eta_min=1e-6)],
                milestones=[warm],
            )
        return CosineAnnealingLR(self.optimizer, T_max=cosine_rounds, eta_min=1e-6)

    def _gen(self) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + self.global_step)
        return g

    # -- one optimisation step ---------------------------------------------
    def _step(self, name: str, task_id: int, idx: np.ndarray,
              gen: torch.Generator) -> Dict[str, float]:
        task = self.registry.task(name)
        spec = task.spec
        x_raw, y = task.fetch("train", idx)
        x_student = preprocess(x_raw, spec, self.device, train=True, generator=gen)
        y = y.to(self.device, non_blocking=True)

        use_amp = self.cfg.amp and self.device.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            feat_s, logits = self.student(x_student, task_id=task_id, expert_id=spec.expert)
            if spec.is_multilabel:
                l_cls = self.bce(logits.float(), y)
            else:
                l_cls = self.ce(logits.float(), y)
            l_con = torch.zeros((), device=self.device)
            if self.teacher is not None:
                x_teacher = preprocess(x_raw, spec, self.device, train=False)
                feat_t = self.teacher(x_teacher, task_id=task_id,
                                      expert_id=spec.expert, return_features=True)
                l_con = nn.functional.mse_loss(feat_s.float(), feat_t.detach().float())
            loss = l_cls + self.cfg.consist_weight * l_con

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.max_grad_norm and self.cfg.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.student.trainable_parameters(),
                                     self.cfg.max_grad_norm)
        self.optimizer.step()

        if self.teacher is not None:
            mom = self.cfg.ema_momentum_3d if spec.is_3d else self.cfg.ema_momentum
            self.teacher.update(self.student, mom,
                                expert_id=spec.expert if self.cfg.ema_scope == "active" else None)

        self.global_step += 1
        return {"loss": float(loss.item()), "cls": float(l_cls.item()),
                "consist": float(l_con.item())}

    # -- round composition --------------------------------------------------
    def _cyclic_plan(self) -> List[Tuple[str, np.ndarray]]:
        plan: List[Tuple[str, np.ndarray]] = []
        for tid, name in enumerate(self.names):
            task = self.registry.task(name)
            gen = self._gen()
            batches = epoch_batches(task.num_samples("train"),
                                    self.cfg.batch_for(task.spec.is_3d),
                                    gen, drop_last=True, shuffle=True)
            if self.cfg.max_batches_per_dataset is not None:
                batches = batches[: self.cfg.max_batches_per_dataset]
            plan.extend((name, b) for b in batches)
        return plan

    def _joint_plan(self) -> List[Tuple[str, np.ndarray]]:
        tickets: List[Tuple[str, np.ndarray]] = []
        for name in self.names:
            task = self.registry.task(name)
            gen = self._gen()
            batches = epoch_batches(task.num_samples("train"),
                                    self.cfg.batch_for(task.spec.is_3d),
                                    gen, drop_last=True, shuffle=True)
            if self.cfg.max_batches_per_dataset is not None:
                batches = batches[: self.cfg.max_batches_per_dataset]
            tickets.extend((name, b) for b in batches)
        order = torch.randperm(len(tickets), generator=self._gen()).tolist()
        return [tickets[i] for i in order]

    # -- public API ---------------------------------------------------------
    def fit(self) -> Dict:
        cfg = self.cfg
        print(f"\n{'=' * 72}\n MOSAIC training | mode={cfg.mode} | rounds={cfg.rounds} | "
              f"datasets={len(self.names)} | device={self.device}\n{'=' * 72}")
        t0 = time.time()
        no_improve = 0

        for r in range(cfg.rounds):
            round_start = time.time()
            plan = self._cyclic_plan() if cfg.mode == "cyclic" else self._joint_plan()
            self.student.train()
            if self.teacher is not None:
                self.teacher.eval()

            agg = {"loss": 0.0, "cls": 0.0, "consist": 0.0}
            per_task_loss: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for i, (name, idx) in enumerate(plan):
                stats = self._step(name, self.names.index(name), idx, self._gen())
                for k in agg:
                    agg[k] += stats[k]
                per_task_loss[name] = per_task_loss.get(name, 0.0) + stats["loss"]
                counts[name] = counts.get(name, 0) + 1
                if cfg.log_every and (i + 1) % cfg.log_every == 0:
                    print(f"  r{r + 1:<3d} step {i + 1:>5d}/{len(plan)} "
                          f"{name:<16s} loss={stats['loss']:.4f} "
                          f"cls={stats['cls']:.4f} con={stats['consist']:.4f}", flush=True)

            n = max(1, len(plan))
            round_loss = {k: v / n for k, v in agg.items()}
            self.scheduler.step()

            record = {
                "round": r + 1,
                "lr": self.optimizer.param_groups[0]["lr"],
                "train_loss": round_loss,
                "per_task_loss": {k: v / counts[k] for k, v in per_task_loss.items()},
                "seconds": time.time() - round_start,
            }

            improved = False
            if cfg.eval_every and (r + 1) % cfg.eval_every == 0:
                val = evaluate_datasets(self.student, self.registry, self.names, "val",
                                        self.device, cfg.eval_batch_size,
                                        cfg.max_batches_per_dataset, cfg.eval_batch_size_3d)
                record["val"] = {k: v for k, v in val.items() if k != "per_task"}
                record["val_per_task"] = val["per_task"]
                print(format_table(val, self.names, f"--- round {r + 1}: student val ---"))
                cur = val["mean_acc"]
                if cur > self.best_acc + cfg.min_delta:
                    self.best_acc, self.best_round = cur, r + 1
                    improved = True
                    no_improve = 0
                    self.save("best.pt", r + 1)
                    print(f"  * new best mean val ACC = {cur * 100:.2f}%")
                else:
                    no_improve += 1
                    print(f"  no improvement ({no_improve}/{cfg.patience})")
                record["best_acc"] = self.best_acc
                record["improved"] = improved

            self._log(record)
            self.history.append(record)
            print(f"[round {r + 1}/{cfg.rounds}] loss={round_loss['loss']:.4f} "
                  f"lr={record['lr']:.2e} time={record['seconds']:.1f}s "
                  f"elapsed={(time.time() - t0) / 60:.1f}min", flush=True)

            if cfg.save_every and (r + 1) % cfg.save_every == 0:
                self.save(f"round{r + 1}.pt", r + 1)

            if no_improve >= cfg.patience:
                print(f"  early stopping at round {r + 1}")
                break
            if cfg.max_hours and (time.time() - t0) / 3600.0 >= cfg.max_hours:
                print(f"  stopping: max_hours={cfg.max_hours} reached")
                break

        # ---- final test evaluation with the best student checkpoint ----
        if (self.out / "best.pt").is_file():
            self.load(self.out / "best.pt")
        test = evaluate_datasets(self.student, self.registry, self.names, "test",
                                 self.device, cfg.eval_batch_size,
                                 cfg.max_batches_per_dataset, cfg.eval_batch_size_3d)
        print(format_table(test, self.names, "=== final test (best student) ==="))
        teacher_test = None
        if self.teacher is not None:
            teacher_test = evaluate_datasets(self.teacher, self.registry, self.names,
                                             "test", self.device, cfg.eval_batch_size,
                                             cfg.max_batches_per_dataset, cfg.eval_batch_size_3d)
            print(format_table(teacher_test, self.names, "=== final test (EMA teacher) ==="))

        summary = {
            "mode": cfg.mode,
            "rounds_run": len(self.history),
            "best_round": self.best_round,
            "best_val_acc": self.best_acc,
            "test": test,
            "teacher_test": teacher_test,
            "elapsed_min": (time.time() - t0) / 60.0,
        }
        with open(self.out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(summary), f, indent=2)
        with open(self.out / "history.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(self.history), f, indent=2)
        print(f"\nfinished in {(time.time() - t0) / 60:.1f} min | "
              f"best val ACC={self.best_acc * 100:.2f}% | "
              f"test ACC={test['mean_acc'] * 100:.2f}% AUC={test['mean_auc'] * 100:.2f}%")
        return summary

    # -- checkpointing ------------------------------------------------------
    def save(self, filename: str, round_idx: int) -> None:
        payload = {
            "round": round_idx,
            "student": self.student.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_acc": self.best_acc,
            "global_step": self.global_step,
            "names": self.names,
            "arch": self.arch,
            "train_cfg": asdict(self.cfg),
        }
        if self.teacher is not None:
            payload["teacher"] = self.teacher.module.state_dict()
        torch.save(payload, self.out / filename)

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.student.load_state_dict(payload["student"])
        if self.teacher is not None and "teacher" in payload:
            self.teacher.module.load_state_dict(payload["teacher"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.best_acc = payload.get("best_acc", 0.0)
        self.global_step = payload.get("global_step", 0)
        print(f"[checkpoint] loaded {path} (round {payload.get('round')})")

    def _log(self, record: Dict) -> None:
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(record)) + "\n")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj
