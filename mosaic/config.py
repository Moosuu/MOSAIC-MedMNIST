"""Dataset registry and the explicit (deterministic) modality->specialist routing table.

The routing table is fixed *before* training and involves no learned gating
(paper, Sec. 2 "Mixture-of-Specialists Adapter"):
    A  Bio-Medical   RGB / microscopic texture        d = 64
    B  Radiology     grayscale / macro geometry       d = 96
    C  Volumetric    3D voxel / spatial structure     d = 192
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

EXPERT_A = "A"
EXPERT_B = "B"
EXPERT_C = "C"

EXPERT_NAMES: Dict[str, str] = {
    EXPERT_A: "Bio-Medical",
    EXPERT_B: "Radiology",
    EXPERT_C: "Volumetric",
}

# Asymmetric bottleneck capacities (paper Fig. 2b / README "Implementation Details").
EXPERT_BOTTLENECKS: Dict[str, int] = {EXPERT_A: 64, EXPERT_B: 96, EXPERT_C: 192}


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one MedMNIST task."""

    name: str
    num_classes: int
    task_type: str            # multi-class | binary-class | multi-label | ordinal-regression
    is_3d: bool
    medmnist_name: str
    expert: str

    @property
    def is_multilabel(self) -> bool:
        return self.task_type == "multi-label"

    @property
    def is_ordinal(self) -> bool:
        return self.task_type == "ordinal-regression"


def _spec(name: str, n_cls: int, task: str, is_3d: bool, expert: str) -> DatasetSpec:
    return DatasetSpec(
        name=name,
        num_classes=n_cls,
        task_type=task,
        is_3d=is_3d,
        medmnist_name=name.lower(),
        expert=expert,
    )


DATASETS: Dict[str, DatasetSpec] = {
    # ---- Specialist A: colour / texture is the diagnostic signal -------------
    "PathMNIST":      _spec("PathMNIST", 9, "multi-class", False, EXPERT_A),
    "BloodMNIST":     _spec("BloodMNIST", 8, "multi-class", False, EXPERT_A),
    "TissueMNIST":    _spec("TissueMNIST", 8, "multi-class", False, EXPERT_A),
    "DermaMNIST":     _spec("DermaMNIST", 7, "multi-class", False, EXPERT_A),
    "RetinaMNIST":    _spec("RetinaMNIST", 5, "ordinal-regression", False, EXPERT_A),
    # ---- Specialist B: shape / contour is the diagnostic signal --------------
    "ChestMNIST":     _spec("ChestMNIST", 14, "multi-label", False, EXPERT_B),
    "PneumoniaMNIST": _spec("PneumoniaMNIST", 2, "binary-class", False, EXPERT_B),
    "BreastMNIST":    _spec("BreastMNIST", 2, "binary-class", False, EXPERT_B),
    "OCTMNIST":       _spec("OCTMNIST", 4, "multi-class", False, EXPERT_B),
    "OrganAMNIST":    _spec("OrganAMNIST", 11, "multi-class", False, EXPERT_B),
    "OrganCMNIST":    _spec("OrganCMNIST", 11, "multi-class", False, EXPERT_B),
    "OrganSMNIST":    _spec("OrganSMNIST", 11, "multi-class", False, EXPERT_B),
    # ---- Specialist C: volumetric spatial structure --------------------------
    "OrganMNIST3D":   _spec("OrganMNIST3D", 11, "multi-class", True, EXPERT_C),
    "NoduleMNIST3D":  _spec("NoduleMNIST3D", 2, "binary-class", True, EXPERT_C),
    "AdrenalMNIST3D": _spec("AdrenalMNIST3D", 2, "binary-class", True, EXPERT_C),
    "VesselMNIST3D":  _spec("VesselMNIST3D", 2, "binary-class", True, EXPERT_C),
    "FractureMNIST3D": _spec("FractureMNIST3D", 3, "multi-class", True, EXPERT_C),
    "SynapseMNIST3D": _spec("SynapseMNIST3D", 2, "binary-class", True, EXPERT_C),
}

DATASETS_2D: List[str] = [n for n, s in DATASETS.items() if not s.is_3d]
DATASETS_3D: List[str] = [n for n, s in DATASETS.items() if s.is_3d]
ALL_DATASETS: List[str] = DATASETS_2D + DATASETS_3D

# 2D/3D interleaved training order (ablation "interleaved" in the README).
INTERLEAVED_DATASETS: List[str] = [
    "PathMNIST", "OrganMNIST3D",
    "DermaMNIST", "NoduleMNIST3D",
    "OCTMNIST", "AdrenalMNIST3D",
    "PneumoniaMNIST", "VesselMNIST3D",
    "ChestMNIST", "FractureMNIST3D",
    "BreastMNIST", "SynapseMNIST3D",
    "BloodMNIST", "TissueMNIST", "RetinaMNIST",
    "OrganAMNIST", "OrganCMNIST", "OrganSMNIST",
]

EXPERT_ROUTING: Dict[str, str] = {n: s.expert for n, s in DATASETS.items()}

DATASETS_EXPERT_A: List[str] = [n for n, e in EXPERT_ROUTING.items() if e == EXPERT_A]
DATASETS_EXPERT_B: List[str] = [n for n, e in EXPERT_ROUTING.items() if e == EXPERT_B]
DATASETS_EXPERT_C: List[str] = [n for n, e in EXPERT_ROUTING.items() if e == EXPERT_C]


def get_spec(name: str) -> DatasetSpec:
    """Return the :class:`DatasetSpec` for ``name``."""
    try:
        return DATASETS[name]
    except KeyError as exc:  # pragma: no cover - user input validation
        raise KeyError(
            f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}"
        ) from exc


def expert_of(name: str) -> str:
    """Deterministic modality tag used by the MoS router."""
    return get_spec(name).expert
