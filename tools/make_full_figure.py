"""Figure: full 18-dataset run vs the paper's Table 1."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN = Path(r"D:\test-medical\runs\full_seed42")
OUT = Path(r"D:\test-medical\runs\full_vs_paper.png")

PAPER = {
    "PathMNIST": 94.71, "BloodMNIST": 99.05, "TissueMNIST": 75.40, "DermaMNIST": 84.67,
    "RetinaMNIST": 82.67, "OCTMNIST": 90.80, "ChestMNIST": 94.82,
    "PneumoniaMNIST": 89.21, "BreastMNIST": 84.62, "OrganAMNIST": 95.92,
    "OrganCMNIST": 92.76, "OrganSMNIST": 80.69, "OrganMNIST3D": 83.88,
    "NoduleMNIST3D": 81.08, "AdrenalMNIST3D": 78.41, "FractureMNIST3D": 45.00,
    "VesselMNIST3D": 88.39, "SynapseMNIST3D": 72.82,
}

s = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
test = s["test"]["per_task"]
names = list(test)

ours = [test[n]["acc"] * 100 for n in names]
ours_tol = [test[n].get("acc_tol1", test[n]["acc"]) * 100 for n in names]
paper = [PAPER[n] for n in names]

fig, ax = plt.subplots(figsize=(13, 4.6))
x = np.arange(len(names))
w = 0.4
ax.bar(x - w / 2, paper, w, label="paper (Table 1)", color="#9aa0a6")
ax.bar(x + w / 2, ours, w, label="this run (exact ACC)", color="#1b6ca8")
ax.bar(x + w / 2, [o - t for o, t in zip(ours, ours_tol)], w,
       bottom=ours, label="+/-1 retina tolerance (paper metric)", color="#e07b39")
ax.set_xticks(x)
ax.set_xticklabels([n.replace("MNIST", "") + ("(3D)" if n.endswith("3D") else "")
                    for n in names], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("test accuracy (%)")
ax.set_ylim(0, 105)
ax.axhline(84.16, ls="--", lw=1, color="#666")
ax.text(0.5, 84.9, "paper mean 84.16", fontsize=7, color="#666")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(axis="y", alpha=0.3)
ax.set_title("Full run (18 datasets, official 224/64, seed 42, stopped at round 22) vs paper Table 1",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)

adj = (np.mean(ours) * len(names) - ours[names.index("RetinaMNIST")]
       + ours_tol[names.index("RetinaMNIST")]) / len(names)
print(f"mean ACC exact: {np.mean(ours):.2f} | with paper's retina metric: {adj:.2f} | paper: 84.16")
