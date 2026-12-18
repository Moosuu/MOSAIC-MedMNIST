"""MOSAIC: Mixture-of-Specialists Adapters for unified 2D/3D medical image classification.

Reference
---------
Huang, S. "Bridging Heterogeneous Medical Datasets via Mixture-of-Specialists
Adapters for Unified Medical Image Classification", MICCAI 2026.
Official code: https://github.com/BurkeBelle/MOSAIC-MedMNIST
"""

from .config import (
    DatasetSpec,
    DATASETS,
    DATASETS_2D,
    DATASETS_3D,
    ALL_DATASETS,
    INTERLEAVED_DATASETS,
    EXPERT_A,
    EXPERT_B,
    EXPERT_C,
    EXPERT_ROUTING,
    EXPERT_BOTTLENECKS,
    EXPERT_NAMES,
    get_spec,
    expert_of,
)
from .model import MosaicModel, EMAModel, build_model, build_teacher, count_parameters
from .engine import Trainer, TrainConfig, evaluate_task, evaluate_datasets, format_table

__all__ = [
    "DatasetSpec", "DATASETS", "DATASETS_2D", "DATASETS_3D", "ALL_DATASETS",
    "INTERLEAVED_DATASETS", "EXPERT_A", "EXPERT_B", "EXPERT_C", "EXPERT_ROUTING",
    "EXPERT_BOTTLENECKS", "EXPERT_NAMES", "get_spec", "expert_of",
    "MosaicModel", "EMAModel", "build_model", "build_teacher", "count_parameters",
    "Trainer", "TrainConfig", "evaluate_task", "evaluate_datasets", "format_table",
]
