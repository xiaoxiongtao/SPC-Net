"""Render a plaque prediction montage for a trained checkpoint.

The montage shows image | GT | prediction | overlay (GT green, prediction red,
overlap yellow) | gated mask, plus the presence score for each selected case.
By default it picks the best/median/worst positive cases and the plaque-free
case with the most false positives.

Examples
--------
python tools/visualize_predictions.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --output tools/vis/spc_net_results.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from evaluation import dice_coeff
from models import build_model
from utils import build_plaque_dataset, make_loader, resolve_path
from utils.postprocess import plaque_gate

SPLITS = ("train", "val", "test", "external", "all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plaque prediction montage")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--root", "--data-root", dest="root", default=None,
                        help="Override the dataset root")
    parser.add_argument("--ids", default="",
                        help="Comma-separated image ids (default: automatic selection)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Presence gate threshold (default: config value)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-width", type=int, default=520)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def load_model(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(state.get("config") or {})
    if not cfg:
        raise SystemExit(f"{path} has no embedded config")
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["pretrained"] = False
    model = build_model(
        model_cfg.pop("name", "spc_net"), in_channels=1, out_channels=1, **model_cfg
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg


@torch.inference_mode()
def infer(dataset, model, device: torch.device, num_workers: int = 0) -> list[dict]:
    rows = []
    for batch in make_loader(dataset, 8, False, num_workers):
        image = batch["image"].to(device)
        out = model(image)
        if not isinstance(out, dict):
            out = {"mask": out}
        probs = torch.sigmoid(out["mask"].float()).cpu().numpy()[:, 0]
        exist = (
            torch.sigmoid(out["exist"].float()).cpu().numpy()
            if out.get("exist") is not None
            else None
        )
        gt = batch["mask"].numpy()[:, 0]
        for k in range(image.size(0)):
            meta = batch["meta"][k]
            rows.append(
                {
                    "id": meta["id"],
                    "gt": gt[k],
                    "prob": probs[k],
                    "exist": None if exist is None else float(exist[k]),
                    "resized_hw": tuple(meta["resized_hw"]),
                }
            )
    return rows


def choose_samples(rows: list[dict], threshold: float) -> list[int]:
    scores = [(i, dice_coeff(r["prob"] > 0.5, r["gt"])) for i, r in enumerate(rows)]
    pos = [(i, d) for i, d in scores if rows[i]["gt"].sum() > 0]
    neg = [(i, d) for i, d in scores if rows[i]["gt"].sum() == 0]

    chosen: list[int] = []
    if pos:
        pos.sort(key=lambda t: t[1], reverse=True)
        chosen.extend([pos[0][0], pos[len(pos) // 2][0], pos[-1][0]])
        gated_off = [
            i for i, _ in pos
            if rows[i]["exist"] is not None and rows[i]["exist"] < threshold
        ]
        extra = [i for i in gated_off if i not in chosen]
        if extra:
            chosen.append(extra[0])
    if neg:
        def fp_area(i: int) -> int:
            return int(((rows[i]["prob"] > 0.5) & ~(rows[i]["gt"] > 0.5)).sum())

        neg.sort(key=lambda t: fp_area(t[0]), reverse=True)
        chosen.extend([i for i, _ in neg if i not in chosen][:1])
    # Keep order unique.
    return list(dict.fromkeys(chosen))


def build_montage(dataset, rows, chosen, out_path: Path, threshold: float, max_width: int):
    max_w = min(max(rows[i]["resized_hw"][1] for i in chosen), max_width)
    ncol = 5
    pad, header, row_h = 6, 24, 268
    width = ncol * (max_w + pad) + pad
    height = header + len(chosen) * row_h
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    labels = ["Image", "GT", "Pred", "Overlay G/R/Y", "Gated"]
    for c, label in enumerate(labels):
        draw.text((pad + c * (max_w + pad), 5), label, fill=(235, 235, 235))

    for row_index, i in enumerate(chosen):
        r = rows[i]
        h, w = r["resized_hw"]
        image = dataset[i]["image"].numpy()[0][:h, :w]
        gray = (image * 255).astype(np.uint8)
        base = np.stack([gray, gray, gray], -1)
        gt = r["gt"][:h, :w] > 0.5
        prob = r["prob"][:h, :w]
        pred = prob > 0.5

        p_gt = base.copy(); p_gt[gt] = [0, 255, 0]
        p_pred = base.copy(); p_pred[pred] = [255, 60, 60]
        p_over = base.copy()
        p_over[gt] = [0, 255, 0]
        p_over[pred] = [255, 60, 60]
        p_over[gt & pred] = [255, 255, 0]

        if r["exist"] is None:
            gated = pred
        else:
            gated = (
                plaque_gate(
                    torch.from_numpy(prob)[None, None],
                    torch.tensor([r["exist"]]),
                    threshold,
                    "hard",
                )[0, 0].numpy() > 0.5
            )
        p_gated = base.copy(); p_gated[gated] = [60, 120, 255]

        y = header + row_index * row_h
        dice = dice_coeff(prob > 0.5, r["gt"])
        info = f"id={r['id']} dice={dice:.3f}"
        if r["exist"] is not None:
            info += (
                f"  p_exist={r['exist']:.3f}  "
                f"{'keep' if r['exist'] >= threshold else 'ZERO'}@{threshold}"
            )
        draw.text((pad, y + 2), info, fill=(235, 235, 235))
        for c, panel in enumerate([base, p_gt, p_pred, p_over, p_gated]):
            im = Image.fromarray(panel).resize((max_w, row_h - 14), Image.NEAREST)
            canvas.paste(im, (pad + c * (max_w + pad), y + 8))

    canvas.save(out_path)
    print(f"saved {out_path} {canvas.size}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_path(args.checkpoint)
    assert checkpoint is not None
    model, cfg = load_model(checkpoint, device)
    if args.root:
        cfg.setdefault("data", {})["root"] = args.root

    dataset = build_plaque_dataset(
        args.split,
        cfg,
        image_size=tuple(cfg.get("data", {}).get("image_size", (512, 512))),
    )
    threshold = (
        args.threshold
        if args.threshold is not None
        else float((cfg.get("plaque", {}) or {}).get("exist_threshold", 0.5))
    )
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.get("data", {}).get("num_workers", 0))
    )
    rows = infer(dataset, model, device, num_workers)

    requested = [s.strip() for s in args.ids.split(",") if s.strip()]
    if requested:
        by_id = {r["id"]: i for i, r in enumerate(rows)}
        missing = [image_id for image_id in requested if image_id not in by_id]
        if missing:
            raise SystemExit(f"Unknown ids for split {args.split}: {missing}")
        chosen = [by_id[image_id] for image_id in requested]
    else:
        chosen = choose_samples(rows, threshold)

    out_path = resolve_path(args.output)
    assert out_path is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    build_montage(dataset, rows, chosen, out_path, threshold, args.max_width)
    for i in chosen:
        r = rows[i]
        print(
            f"  id={r['id']} dice={dice_coeff(r['prob'] > 0.5, r['gt']):.3f}"
            + (f" p_exist={r['exist']:.3f}" if r["exist"] is not None else "")
        )


if __name__ == "__main__":
    main()
