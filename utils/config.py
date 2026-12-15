"""Configuration, dataset construction and runtime helpers."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def resolve_path(value) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config: {path}")
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def safe_name(value: str) -> str:
    return str(value).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device(name: str | None) -> torch.device:
    requested = (name or "cuda").lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable, falling back to CPU")
        requested = "cpu"
    return torch.device(requested)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_plaque_dataset(
    split: str,
    cfg: dict,
    image_size: tuple[int, int] | None = None,
    return_meta: bool = True,
    transform=None,
) -> Dataset:
    """Build the plaque dataset for ``split``."""
    from datasets import PlaqueDataset

    data = cfg.get("data", {})
    size = tuple(image_size or data.get("image_size", (512, 512)))
    return PlaqueDataset(
        root=data.get("root"),
        split=split,
        image_size=size,
        normalize=data.get("normalize", "none"),
        return_meta=return_meta,
        transform=transform,
        missing_mask=data.get("missing_mask", "zero"),
        exclude_empty=bool(data.get("exclude_empty", False)),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    sampler: Sampler | None = None,
) -> DataLoader:
    from datasets.transforms import collate_dataset_batch, worker_init_fn

    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_dataset_batch,
        drop_last=False,
    )
    if num_workers > 0:
        kwargs["worker_init_fn"] = worker_init_fn
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


def build_optimizer(params, cfg: dict) -> torch.optim.Optimizer:
    opt = cfg.get("optimizer", {}) or {}
    name = str(opt.get("name", "adamw")).lower()
    lr = float(opt.get("lr", 1e-4))
    weight_decay = float(opt.get("weight_decay", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(opt.get("momentum", 0.9)),
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer, cfg: dict):
    sched = cfg.get("scheduler", {}) or {}
    name = str(sched.get("name", "cosine")).lower()
    epochs = int(cfg.get("training", {}).get("epochs", 100))
    if name in {"none", "null"}:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=float(sched.get("eta_min", 1e-6))
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched.get("step_size", 30)),
            gamma=float(sched.get("gamma", 0.1)),
        )
    raise ValueError(f"Unknown scheduler: {name}")
