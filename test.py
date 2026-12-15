"""Evaluate a trained plaque segmentation checkpoint.

The official ``test`` folder is the validation set used during training and
the default evaluation split here.  For an unbiased final check, evaluate on
external data with ``--split external``.

Examples
--------
python test.py --checkpoint experiments/spc_net/seed_42/best.pth
python test.py --run-dir experiments/spc_net --all-seeds
python test.py --checkpoint ... --split external --data-root /path/to/external
python test.py --checkpoint ... --save-masks
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.transforms import collate_dataset_batch, default_eval_transform
from evaluation import (
    aggregate_metrics,
    compute_metrics,
    model_stats,
    presence_metrics,
)
from models import build_model
from utils import (
    build_device,
    build_plaque_dataset,
    resolve_path,
    safe_name,
)
from utils.postprocess import plaque_gate

SPLITS = ("train", "val", "test", "external", "all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a carotid plaque checkpoint")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--run-dir", default=None, help="Directory with seed_<s>/best.pth")
    parser.add_argument("--seed", type=int, default=None, help="Seed under --run-dir")
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Evaluate every seed_<s>/best.pth under --run-dir",
    )
    parser.add_argument("--split", default=None, choices=SPLITS)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--plaque-threshold",
        type=float,
        default=None,
        help="Override the plaque presence-gate threshold (0 = no gating)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override the dataset root (e.g. for external validation)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def build_eval_dataset(cfg: dict, split: str | None):
    data = cfg.get("data", {})
    image_size = tuple(data.get("image_size", (512, 512)))
    normalize = data.get("normalize", "none")
    transform = default_eval_transform(normalize=normalize)
    split = split or "test"
    return build_plaque_dataset(
        split, cfg,
        image_size=image_size, return_meta=True, transform=transform,
    ), split


def resolve_plaque_threshold(checkpoint_path: Path, cfg: dict) -> float:
    """Per-run calibrated threshold if present, else the config default."""
    thr_file = checkpoint_path.parent / "exist_threshold.json"
    if thr_file.exists():
        try:
            with open(thr_file, "r", encoding="utf-8") as handle:
                return float(json.load(handle)["threshold"])
        except Exception:
            pass
    return float((cfg.get("plaque", {}) or {}).get("exist_threshold", 0.5))


def evaluate_checkpoint(path: Path, args: argparse.Namespace) -> dict:
    device = build_device(args.device)
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(state.get("config") or {})
    if not cfg:
        raise SystemExit(f"Checkpoint {path} has no embedded config")
    if args.data_root:
        cfg.setdefault("data", {})["root"] = args.data_root
    seed = int(cfg.get("seed", 0))

    model_cfg = dict(cfg.get("model", {}))
    # The checkpoint carries the weights; do not re-download ImageNet weights.
    model_cfg["pretrained"] = False
    model = build_model(
        model_cfg.pop("name", "spc_net"), in_channels=1, out_channels=1, **model_cfg
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()

    dataset, split_name = build_eval_dataset(cfg, args.split)
    print(dataset.summary() if hasattr(dataset, "summary") else "")
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.get("data", {}).get("num_workers", 4))
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_dataset_batch,
    )

    image_size = tuple(cfg.get("data", {}).get("image_size", (512, 512)))
    stats = model_stats(model, input_size=(1, 1, *image_size), device=device)
    flops = f"{stats['gflops']:.2f}G" if stats.get("gflops") is not None else "n/a"
    print(
        f"Complexity: params={stats['params_m']:.3f}M | FLOPs={flops} | "
        f"FPS={stats['fps']:.1f} | latency={stats['latency_ms']:.2f} ms"
    )

    if args.output_dir:
        out_dir = resolve_path(args.output_dir)
        assert out_dir is not None
        if args.all_seeds:  # keep per-seed results separate
            out_dir = out_dir / f"seed_{seed}"
    else:
        out_dir = path.parent / "eval" / safe_name(split_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    if args.save_masks:
        pred_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    scores: list[float] = []
    labels: list[float] = []
    pixel_spacing_mm = cfg.get("data", {}).get("pixel_spacing_mm")
    plaque_threshold = (
        args.plaque_threshold
        if args.plaque_threshold is not None
        else resolve_plaque_threshold(path, cfg)
    )

    pbar = tqdm(loader, desc=f"test [{split_name}]", dynamic_ncols=True)
    for batch in pbar:
        image = batch["image"].to(device, non_blocking=True)
        with torch.inference_mode():
            outputs = model(image)
            if not isinstance(outputs, dict):
                outputs = {"mask": outputs}
            probs = torch.sigmoid(outputs["mask"].float())
        ungated = None
        if outputs.get("exist") is not None:
            exist = torch.sigmoid(outputs["exist"].float())
            gated = plaque_gate(probs, exist, plaque_threshold, mode="hard")
            pred = (gated > 0.5).cpu().numpy()
            ungated = (probs > 0.5).cpu().numpy()
            scores.extend(exist.cpu().tolist())
            labels.extend(batch["presence"].cpu().tolist())
        else:
            pred = (probs > 0.5).cpu().numpy()
        gt = batch["mask"].cpu().numpy()
        metas = batch.get("meta", [None] * image.size(0))

        for k in range(image.size(0)):
            meta = metas[k] or {}
            row = compute_metrics(
                pred[k, 0],
                gt[k, 0],
                pixel_spacing_mm=pixel_spacing_mm,
            )
            row["id"] = meta.get("id", "")
            if ungated is not None:
                ung = compute_metrics(
                    ungated[k, 0],
                    gt[k, 0],
                    pixel_spacing_mm=pixel_spacing_mm,
                )
                row["dice_ungated"] = ung["dice"]
                row["hd95_ungated"] = ung["hd95"]
            rows.append(row)

            if args.save_masks:
                name = safe_name(meta.get("id", f"sample_{len(rows)}"))
                Image.fromarray(pred[k, 0].astype(np.uint8) * 255).save(pred_dir / f"{name}.png")

        if rows:
            pbar.set_postfix(dice=f"{np.nanmean([r['dice'] for r in rows]):.4f}")

    summary = aggregate_metrics(rows)
    if scores:
        summary.update(presence_metrics(scores, labels))
        summary["plaque_threshold"] = plaque_threshold
    summary.update(
        {
            "split": split_name,
            "seed": seed,
            "checkpoint": str(path),
            "n_samples": len(rows),
        }
    )
    summary.update(
        {
            key: stats[key]
            for key in ("params", "params_m", "flops", "gflops", "fps", "latency_ms")
            if stats.get(key) is not None
        }
    )
    summary["model_stats"] = stats

    with open(out_dir / "model_stats.json", "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, default=str)
    with open(out_dir / "test_metrics.csv", "w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "test_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    print("\nSummary")
    for key in sorted(summary):
        value = summary[key]
        if isinstance(value, float):
            print(f"  {key:24s} {value:.4f}")
        else:
            print(f"  {key:24s} {value}")
    print(f"\nSaved to {out_dir}")
    return summary


def aggregate_runs(summaries: list[dict]) -> dict:
    keys = sorted({key for s in summaries for key in s})
    out: dict[str, dict] = {}
    for key in keys:
        values = [
            float(s[key])
            for s in summaries
            if isinstance(s.get(key), (int, float)) and np.isfinite(float(s[key]))
        ]
        if values:
            out[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n_runs": len(values),
            }
    return out


def discover_seeds(run_dir: Path) -> list[int]:
    """Seed indices that already have ``seed_<s>/best.pth``."""
    seeds: list[int] = []
    for folder in sorted(run_dir.glob("seed_*")):
        if folder.is_dir() and (folder / "best.pth").exists():
            try:
                seeds.append(int(folder.name.split("_")[-1]))
            except ValueError:
                continue
    return seeds


def main() -> None:
    args = parse_args()
    if args.checkpoint is None and args.run_dir is None:
        raise SystemExit("Provide --checkpoint or --run-dir")

    if args.run_dir is not None:
        run_dir = resolve_path(args.run_dir)
        assert run_dir is not None
        available = discover_seeds(run_dir)
        if not available:
            raise SystemExit(f"No seed_<s>/best.pth under {run_dir}")
        if args.all_seeds:
            seeds = available
        elif args.seed is not None:
            if args.seed not in available:
                raise SystemExit(f"seed {args.seed} not found under {run_dir}")
            seeds = [args.seed]
        else:
            seeds = [available[0]]
        checkpoints = [run_dir / f"seed_{seed}" / "best.pth" for seed in seeds]
    else:
        checkpoints = [resolve_path(args.checkpoint)]
        seeds = [args.seed]

    summaries = []
    for checkpoint, seed in zip(checkpoints, seeds):
        assert checkpoint is not None
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        print(f"\n=== seed {seed} ===" if seed is not None else "")
        summary = evaluate_checkpoint(checkpoint, args)
        summaries.append(summary)

    if len(summaries) > 1:
        agg = aggregate_runs(summaries)
        if args.output_dir:
            agg_dir = resolve_path(args.output_dir)
        else:
            agg_dir = checkpoints[0].parent.parent
        assert agg_dir is not None
        agg_dir.mkdir(parents=True, exist_ok=True)
        path = agg_dir / "all_seeds_summary.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(agg, handle, indent=2)
        print(f"\nAcross {len(summaries)} seeds -> {path}")
        for key in ("dice", "dice_pos", "dice_neg", "iou", "hd95", "assd", "cldice",
                    "fp_pixels", "exist_auroc", "exist_f1"):
            if key in agg:
                print(f"  {key:16s} {agg[key]['mean']:.4f} +/- {agg[key]['std']:.4f}")


if __name__ == "__main__":
    main()
