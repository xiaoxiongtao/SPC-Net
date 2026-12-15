"""Shared helpers for the plaque-segmentation scripts (config, data, runtime)."""

from __future__ import annotations

from .config import (
    PROJECT_ROOT,
    build_device,
    build_optimizer,
    build_plaque_dataset,
    build_scheduler,
    deep_update,
    load_config,
    make_loader,
    resolve_path,
    safe_name,
    set_seed,
)

__all__ = [
    "PROJECT_ROOT",
    "build_device",
    "build_optimizer",
    "build_plaque_dataset",
    "build_scheduler",
    "deep_update",
    "load_config",
    "make_loader",
    "resolve_path",
    "safe_name",
    "set_seed",
]
