"""Train a carotid plaque segmentation model.

The official ``train`` folder is used for training and the official ``test``
folder for validation.  Instead of k-fold cross-validation, repeat training
with different random seeds and report mean ± std across runs.

Examples
--------
python train.py --config configs/spc_net.yaml --seed 42
python train.py --config configs/spc_net.yaml --all-seeds
python train.py --config configs/spc_net.yaml --seeds 42,43,44
python train.py --config configs/spc_net.yaml --seed 42 --smoke

Checkpoints are written to ``<output_dir>/seed_<s>/best.pth``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

import torch

from evaluation import model_stats
from losses import build_objective
from models import build_model
from trainers import Trainer
from utils import (
    build_device,
    build_optimizer,
    build_plaque_dataset,
    build_scheduler,
    deep_update,
    load_config,
    make_loader,
    resolve_path,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a plaque segmentation model")
    parser.add_argument("--config", default="configs/spc_net.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds, e.g. 42,43,44",
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Run every seed listed in the config (top-level 'seeds')",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override data.root from the config",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    overrides: dict = {}
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides.setdefault("data", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides.setdefault("optimizer", {})["lr"] = args.lr
    if args.num_workers is not None:
        overrides.setdefault("data", {})["num_workers"] = args.num_workers
    if args.smoke:
        deep_update(
            cfg,
            {
                "training": {
                    "epochs": 1,
                    "limit_train_batches": 2,
                    "early_stopping_patience": 0,
                },
                "data": {"batch_size": 2, "num_workers": 0},
            },
        )
    if overrides:
        deep_update(cfg, overrides)
    return cfg


def resolve_seeds(cfg: dict, args: argparse.Namespace) -> list[int]:
    """Seeds to run: ``--seeds`` > ``--seed`` > config ``seeds``/``seed``."""
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [int(s) for s in (cfg.get("seeds") or [cfg.get("seed", 42)])]
        if not args.all_seeds:
            seeds = seeds[:1]
    if not seeds:
        raise SystemExit("No seeds to run")
    return seeds


def run_seed(cfg: dict, seed: int, device: torch.device, output_root: Path) -> Path:
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = int(seed)
    set_seed(int(seed))

    data_cfg = cfg.get("data", {})
    image_size = tuple(data_cfg.get("image_size", (512, 512)))
    batch_size = int(data_cfg.get("batch_size", 8))
    num_workers = int(data_cfg.get("num_workers", 0))

    # Official train -> training; official test -> validation.
    train_ds = build_plaque_dataset("train", cfg, image_size=image_size)
    val_ds = build_plaque_dataset("val", cfg, image_size=image_size)
    train_loader = make_loader(train_ds, batch_size, True, num_workers)
    val_loader = make_loader(val_ds, batch_size, False, num_workers)
    print(f"[seed {seed}] train={len(train_ds)} val={len(val_ds)}")

    model_cfg = dict(cfg.get("model", {}))
    model = build_model(
        model_cfg.pop("name", "spc_net"), in_channels=1, out_channels=1, **model_cfg
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[seed {seed}] model params={n_params / 1e6:.3f}M")

    objective = build_objective(cfg)
    optimizer = build_optimizer(model.parameters(), cfg)
    scheduler = build_scheduler(optimizer, cfg)

    stats = model_stats(model, input_size=(1, 1, *image_size), device=device)
    print(
        f"[seed {seed}] complexity: params={stats['params_m']:.3f}M | "
        f"FLOPs={stats['gflops']:.2f}G | FPS={stats['fps']:.1f}"
        if stats.get("gflops") is not None
        else f"[seed {seed}] complexity: params={stats['params_m']:.3f}M"
    )

    save_dir = output_root / f"seed_{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)
    with open(save_dir / "model_stats.json", "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, default=str)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=cfg,
        save_dir=save_dir,
        model_stats=stats,
    )
    trainer.train()
    return save_dir


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg.setdefault("data", {})["root"] = args.data_root
    cfg = apply_overrides(cfg, args)

    device = build_device(args.device or cfg.get("device", "cuda"))
    output_root = resolve_path(
        args.output_dir
        or ("experiments/smoke" if args.smoke else cfg.get("output_dir", "experiments/spc_net"))
    )
    assert output_root is not None
    seeds = resolve_seeds(cfg, args)

    print(f"device: {device} | seeds: {seeds}")
    print(f"config: {cfg.get('_config_path')}")
    print(f"data: {cfg.get('data', {}).get('root')}")
    for seed in seeds:
        save_dir = run_seed(cfg, seed, device, output_root)
        print(f"[seed {seed}] saved to {save_dir}")


if __name__ == "__main__":
    main()
