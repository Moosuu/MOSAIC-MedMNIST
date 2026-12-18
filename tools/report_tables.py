"""Emit markdown tables for the scaled experiment (used to build RESULTS.md)."""
import json
from pathlib import Path

ROOT = Path(r"D:\test-medical\runs")
RUNS = {
    "mosaic_w1": ROOT / "mosaic_w1_seed42",
    "joint_w1": ROOT / "joint_w1_seed42",
    "mosaic_w5": ROOT / "mosaic_seed42",
    "joint_w5": ROOT / "joint_seed42",
    "single": ROOT / "single_seed42",
}


def summary(kind):
    p = RUNS[kind] / "summary.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("test", d)


def agg(kind, key):
    d = summary(kind)
    if not d:
        return None
    if "per_task" in d:
        return d.get(key)
    return d.get(key)


def pct(v):
    return "n/a" if v is None else f"{v * 100:.2f}"


def per_task(kind):
    d = summary(kind)
    if not d:
        return {}
    return d.get("per_task", d.get("per_task", d))


print("## table A: summary")
print("| run | ACC | AUC | 2D ACC | 3D ACC |")
print("|:--|--:|--:|--:|--:|")
for label, kind in (("MOSAIC (warmup=1)", "mosaic_w1"), ("Joint (warmup=1)", "joint_w1"),
                    ("MOSAIC (paper warmup=5)", "mosaic_w5"), ("Joint (warmup=5)", "joint_w5"),
                    ("Single-task", "single")):
    a, u = agg(kind, "mean_acc"), agg(kind, "mean_auc")
    a2, a3 = agg(kind, "mean_acc_2d"), agg(kind, "mean_acc_3d")
    print(f"| {label} | {pct(a)} | {pct(u)} | {pct(a2)} | {pct(a3)} |")

print()
print("## table B: per dataset (fair schedule)")
names = list(per_task("mosaic_w1"))
print("| dataset | expert | MOSAIC ACC | MOSAIC AUC | Joint ACC | Joint AUC | Single ACC |")
print("|:--|:-:|--:|--:|--:|--:|--:|")
experts = {"DermaMNIST": "A", "BloodMNIST": "A", "RetinaMNIST": "A", "BreastMNIST": "B",
           "PneumoniaMNIST": "B", "OrganCMNIST": "B", "AdrenalMNIST3D": "C",
           "VesselMNIST3D": "C", "FractureMNIST3D": "C"}
for n in names:
    m = per_task("mosaic_w1")[n]
    j = per_task("joint_w1").get(n, {})
    s = per_task("single").get(n, {})
    print(f"| {n} | {experts.get(n, '?')} | {m['acc'] * 100:.2f} | {m['auc'] * 100:.2f} | "
          f"{j.get('acc', 0) * 100:.2f} | {j.get('auc', 0) * 100:.2f} | "
          f"{s.get('acc', 0) * 100:.2f} |")

print()
print("## analysis")
for label, kind in (("MOSAIC (warmup=1)", "mosaic_w1"), ("Joint (warmup=1)", "joint_w1"),
                    ("MOSAIC (warmup=5)", "mosaic_w5"), ("Joint (warmup=5)", "joint_w5")):
    p = RUNS[kind] / "analysis.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    wc = d.get("weight_cosine", {})
    print(f"- **{label}**: CKA intra={d['cka_intra_specialist']:.4f} "
          f"inter={d['cka_inter_specialist']:.4f}; per specialist "
          f"A={d['cka_per_specialist']['A']:.4f} B={d['cka_per_specialist']['B']:.4f} "
          f"C={d['cka_per_specialist']['C']:.4f}; weight cos "
          + ", ".join(f"{k}={v:+.4f}" for k, v in wc.items()))
