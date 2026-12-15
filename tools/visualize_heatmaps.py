"""Grad-CAM / LayerCAM heatmaps for the plaque segmentation model.

For a trained checkpoint, computes heatmaps at the four encoder stages
(strides 4/8/16/32) and the three decoder stages, and overlays each map on the
input image.  The score is the sum of logits over the predicted foreground,
so the maps show where the network looks when it predicts plaque.

LayerCAM is the default because Grad-CAM's global-average weights are unstable
at the deeper stages.

Examples
--------
# best / median / worst test samples
python tools/visualize_heatmaps.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --output tools/vis/spc_net_layercam.png

# specific images
python tools/visualize_heatmaps.py --checkpoint ... --ids 526,536

# every test image, one PNG per image
python tools/visualize_heatmaps.py --checkpoint ... --all \
    --output-dir tools/vis/gradcam_plaque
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
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from torch.utils.data import DataLoader, Subset

from datasets.transforms import collate_dataset_batch, default_eval_transform
from evaluation import dice_coeff
from models import build_model
from utils import build_device, build_plaque_dataset, safe_name

SPLITS = ("train", "val", "test", "external", "all")
GREEN = (0, 230, 0)
RED = (255, 60, 60)
WHITE = (255, 255, 255)
HEAT = colormaps["turbo"]


# ---------------------------------------------------------------------------
# Model / data
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grad-CAM feature heatmaps")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--root", "--data-root", dest="root", default=None)
    parser.add_argument(
        "--ids", default="",
        help="Comma-separated image ids; default = best/median/worst by Dice",
    )
    parser.add_argument(
        "--extra-ids", default="",
        help="Extra ids appended to the automatic best/median/worst selection",
    )
    parser.add_argument("--output", default="tools/vis/gradcam.png")
    parser.add_argument("--all", action="store_true", help="Also save one PNG per image")
    parser.add_argument("--output-dir", default=None, help="Directory for --all images")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.55, help="Heatmap blend")
    parser.add_argument(
        "--method", choices=("gradcam", "layercam"), default="layercam",
        help="gradcam: global-average weights; layercam: per-pixel gradient weights",
    )
    parser.add_argument(
        "--target", choices=("mask", "exist"), default="mask",
        help="mask: segmentation heatmap; exist: presence-classification heatmap",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_checkpoint(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(state.get("config") or {})
    if not cfg:
        raise SystemExit(f"{path} has no embedded config")
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["pretrained"] = False
    name = model_cfg.pop("name", "spc_net")
    model = build_model(name, in_channels=1, out_channels=1, **model_cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, cfg


def build_dataset(cfg: dict, split: str, root: str | None):
    data = cfg.setdefault("data", {})
    if root:
        data["root"] = root
    image_size = tuple(data.get("image_size", (512, 512)))
    normalize = data.get("normalize", "none")
    dataset = build_plaque_dataset(
        split,
        cfg,
        image_size=image_size,
        return_meta=True,
        transform=default_eval_transform(normalize=normalize),
    )
    return dataset, image_size


def dataset_ids(dataset) -> list[str]:
    return [dataset.records[j]["id"] for j in dataset.indices]


def sample_by_id(dataset, ids: list[str], image_id: str):
    return dataset[ids.index(image_id)]


# ---------------------------------------------------------------------------
# Grad-CAM plumbing
# ---------------------------------------------------------------------------


class CamLayer:
    def __init__(self, name: str, module: torch.nn.Module):
        self.name = name
        self.module = module
        self.act: torch.Tensor | None = None
        self.grad: torch.Tensor | None = None
        self.handle = None

    def attach(self):
        def forward_hook(_module, _inputs, output):
            self.act = output
            output.register_hook(self._save_grad)

        self.handle = self.module.register_forward_hook(forward_hook)

    def _save_grad(self, grad):
        self.grad = grad

    def clear(self):
        self.act = None
        self.grad = None

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def cam_layers(model) -> list[CamLayer]:
    layers: list[CamLayer] = []
    if hasattr(model, "features") and hasattr(model, "taps"):
        strides = [4, 8, 16, 32]
        for i, tap in enumerate(model.taps):
            label = f"Enc s{strides[i] if i < len(strides) else '?'}"
            layers.append(CamLayer(label, model.features[tap]))

    # Plain U-Net: encoder blocks at strides 1/2/4/8, bottleneck at stride 16.
    encoders = getattr(model, "encoders", None)
    if isinstance(encoders, torch.nn.ModuleList):
        for depth, module in enumerate(encoders):
            layers.append(CamLayer(f"Enc s{2 ** depth}", module))
        bottleneck = getattr(model, "bottleneck", None)
        if bottleneck is not None:
            layers.append(CamLayer(f"Enc s{2 ** len(encoders)}", bottleneck))

    decoder = getattr(model, "decoder", None)
    if decoder is not None:
        modules = decoder
    elif all(hasattr(model, a) for a in ("dec3", "dec2", "dec1")):
        # SPCNet exposes the decoder stages directly.
        modules = model
    else:
        modules = None
    if modules is not None:
        for attr, label in (("dec3", "Dec s16"), ("dec2", "Dec s8"), ("dec1", "Dec s4")):
            module = getattr(modules, attr, None)
            if module is not None:
                layers.append(CamLayer(label, module))

    # Plain U-Net decoder blocks, fine -> coarse?  list order is coarse -> fine.
    decoders = getattr(model, "decoders", None)
    if isinstance(decoders, torch.nn.ModuleList):
        n = len(decoders)
        for i, module in enumerate(decoders):
            layers.append(CamLayer(f"Dec s{2 ** (n - 1 - i)}", module))

    if not layers:
        raise SystemExit("No supported feature layers found for this model")
    return layers


def compute_cams(
    layers: list[CamLayer],
    logits: torch.Tensor,
    size: tuple[int, int],
    method: str = "gradcam",
    score: torch.Tensor | None = None,
):
    if score is None:
        probs = torch.sigmoid(logits.float())
        pred = probs > 0.5
        if pred.any():
            score = (logits.float() * pred.float()).sum()
        else:
            score = logits.float().mean()
    else:
        score = score.float().sum()
    for layer in layers:
        layer.module.zero_grad(set_to_none=True)
    score.backward()

    cams: dict[str, np.ndarray] = {}
    for layer in layers:
        if layer.act is None or layer.grad is None:
            cams[layer.name] = np.zeros(size, dtype=np.float32)
            continue
        act = layer.act.detach().float()
        grad = layer.grad.detach().float()
        if method == "layercam":
            cam = F.relu((grad * act).sum(dim=1, keepdim=True))
        else:
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
        # Keep the raw map; normalisation happens after cropping away the
        # letterbox padding, otherwise the padding border can dominate.
        cams[layer.name] = cam[0, 0].cpu().numpy().astype(np.float32)
    return cams


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    vmax = float(cam.max())
    if vmax <= 1e-8:
        return np.zeros_like(cam)
    return np.clip(cam / vmax, 0.0, 1.0)


@torch.inference_mode()
def predict(model, image: torch.Tensor):
    output = model(image)
    logits = output["mask"] if isinstance(output, dict) else output
    return torch.sigmoid(logits.float())


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def gray_rgb(image: np.ndarray) -> np.ndarray:
    gray = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], -1)


def mask_overlay(image: np.ndarray, mask: np.ndarray, color) -> np.ndarray:
    rgb = gray_rgb(image)
    rgb[np.asarray(mask) > 0.5] = color
    return rgb


def heat_overlay(image: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    base = gray_rgb(image).astype(np.float32)
    heat = (HEAT(cam)[..., :3] * 255.0).astype(np.float32)
    out = (1.0 - alpha) * base + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def add_contour(panel: np.ndarray, mask: np.ndarray, color=WHITE) -> np.ndarray:
    mask = np.asarray(mask) > 0.5
    if not mask.any():
        return panel
    edge = mask & ~binary_erosion(mask, iterations=1)
    panel = panel.copy()
    panel[edge] = color
    return panel


def add_panel(canvas, panel, label, cell_w, cell_h, x, y):
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 4, y), label, fill=(235, 235, 235))
    im = Image.fromarray(panel)
    scale = min((cell_w - 10) / im.width, (cell_h - 48) / im.height)
    im = im.resize(
        (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
        Image.BILINEAR,
    )
    canvas.paste(im, (x + (cell_w - im.width) // 2, y + 36))
    draw.rectangle([x, y + 34, x + cell_w - 1, y + cell_h - 1], outline=(55, 55, 55))


def colorbar(canvas, x, y, width=240, height=14):
    draw = ImageDraw.Draw(canvas)
    for i in range(width):
        color = tuple(int(c * 255) for c in HEAT(i / (width - 1))[:3])
        draw.line([(x + i, y), (x + i, y + height)], fill=color)
    draw.text((x, y + height + 3), "0", fill=(210, 210, 210))
    draw.text((x + width - 12, y + height + 3), "1", fill=(210, 210, 210))
    draw.text((x + width + 10, y + height + 3), "Grad-CAM", fill=(210, 210, 210))


def render_figure(rows, layer_names, out_path: Path, alpha: float, method: str):
    """rows: list of dicts with id, dice, image, gt, pred, cams."""
    cols = 3 + len(layer_names)
    cell_w, cell_h = 300, 330
    width = cell_w * cols
    height = cell_h * len(rows) + 50
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    headers = ["Image", "GT", "Prediction"] + layer_names
    draw = ImageDraw.Draw(canvas)
    for c, label in enumerate(headers):
        draw.text((c * cell_w + 6, 6), label, fill=(240, 240, 240))
    draw.text(
        (6, 20),
        f"{method}: white contour = GT boundary",
        fill=(160, 160, 160),
    )

    for r, row in enumerate(rows):
        y = 34 + r * cell_h
        draw.text(
            (6, y + 2),
            f"{row['id']}   Dice={row['dice']:.3f}",
            fill=(255, 255, 255),
        )
        panels = [
            ("Image", gray_rgb(row["image"])),
            ("GT", mask_overlay(row["image"], row["gt"], GREEN)),
            ("Prediction", mask_overlay(row["image"], row["pred"], RED)),
        ]
        for name in layer_names:
            panel = heat_overlay(row["image"], row["cams"][name], alpha)
            panels.append((name, add_contour(panel, row["gt"])))
        for c, (_label, panel) in enumerate(panels):
            add_panel(canvas, panel, headers[c], cell_w, cell_h, c * cell_w, y + 8)

    colorbar(canvas, width - 300, height - 22, 220, 12)
    canvas.save(out_path)
    print("saved", out_path, canvas.size)


def render_single(row, layer_names, out_path: Path, alpha: float, method: str):
    cols = 3 + len(layer_names)
    cell_w, cell_h = 280, 310
    width = cell_w * cols
    canvas = Image.new("RGB", (width, cell_h + 40), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    headers = ["Image", "GT", "Prediction"] + layer_names
    for c, label in enumerate(headers):
        draw.text((c * cell_w + 6, 6), label, fill=(240, 240, 240))
    panels = [
        gray_rgb(row["image"]),
        mask_overlay(row["image"], row["gt"], GREEN),
        mask_overlay(row["image"], row["pred"], RED),
    ]
    for name in layer_names:
        panels.append(add_contour(heat_overlay(row["image"], row["cams"][name], alpha), row["gt"]))
    for c, panel in enumerate(panels):
        add_panel(canvas, panel, headers[c], cell_w, cell_h, c * cell_w, 22)
    draw.text(
        (6, cell_h + 26),
        f"{row['id']}  Dice={row['dice']:.3f}  ({method})",
        fill=(255, 255, 255),
    )
    canvas.save(out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def infer_rows(model, dataset, ids_to_use, device, batch_size, num_workers):
    """Run the model without hooks to get predictions and Dice for chosen ids."""
    subset = Subset(dataset, ids_to_use)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_dataset_batch,
    )
    results = {}
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device)
            probs = predict(model, image).cpu()
            gt = batch["mask"]
            metas = batch.get("meta", [None] * image.size(0))
            for k in range(image.size(0)):
                pred = probs[k, 0].numpy() > 0.5
                results[metas[k]["id"]] = {
                    "pred": pred,
                    "dice": float(dice_coeff(pred, gt[k, 0].numpy() > 0.5)),
                }
    return results


def main() -> None:
    args = parse_args()
    device = build_device(args.device)
    ckpt = Path(args.checkpoint)
    model, cfg = load_checkpoint(ckpt, device)
    dataset, _ = build_dataset(cfg, args.split, args.root)
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.get("data", {}).get("num_workers", 0))
    )
    ids = dataset_ids(dataset)

    requested = [s.strip() for s in args.ids.split(",") if s.strip()]
    extras = [s.strip() for s in args.extra_ids.split(",") if s.strip()]
    for image_id in requested + extras:
        if image_id not in ids:
            raise SystemExit(f"{image_id} is not in {args.split}")

    # Predictions for the requested images (or all, when auto-selecting).
    if not requested:
        all_rows = infer_rows(model, dataset, list(range(len(dataset))), device, args.batch_size, num_workers)
        ranked = sorted(all_rows, key=lambda k: all_rows[k]["dice"])
        n = len(ranked)
        selected = [ranked[-1], ranked[n // 2], ranked[0]]
        for image_id in extras:
            if image_id not in selected:
                selected.append(image_id)
        print("auto selection:", [(k, round(all_rows[k]["dice"], 3)) for k in selected])
    else:
        all_rows = infer_rows(model, dataset, [ids.index(i) for i in requested], device, args.batch_size, num_workers)
        selected = requested + [i for i in extras if i not in requested]

    if args.max_samples:
        selected = selected[: args.max_samples]

    layers = cam_layers(model)
    for layer in layers:
        layer.attach()
    encoder_names = [l.name for l in layers if l.name.startswith("Enc")]
    decoder_names = [l.name for l in layers if l.name.startswith("Dec")]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_dir = None
    if args.all:
        all_dir = Path(args.output_dir) if args.output_dir else out_path.with_suffix("")
        all_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    loop_ids = ids if args.all else selected
    for image_id in loop_ids:
        sample = sample_by_id(dataset, ids, image_id)
        h, w = sample["meta"]["resized_hw"]
        image = sample["image"][None].to(device)
        for layer in layers:
            layer.clear()
        model.zero_grad(set_to_none=True)
        outputs = model(image)
        if isinstance(outputs, dict):
            logits = outputs["mask"]
            if args.target == "exist":
                if outputs.get("exist") is None:
                    raise SystemExit("--target exist requires a presence head")
                score = outputs["exist"]
            else:
                score = None
        else:
            logits = outputs
            score = None
        cams = compute_cams(
            layers,
            logits,
            (image.shape[-2], image.shape[-1]),
            method=args.method,
            score=score,
        )
        pred = (torch.sigmoid(logits.float())[0, 0].detach().cpu().numpy() > 0.5)[:h, :w]
        gt = sample["mask"][0].numpy()[:h, :w] > 0.5
        row = {
            "id": image_id,
            "dice": float(dice_coeff(pred, gt)),
            "image": sample["image"][0].numpy()[:h, :w],
            "gt": gt,
            "pred": pred,
            "cams": {
                name: normalize_cam(cam[:h, :w]) for name, cam in cams.items()
            },
        }
        rows.append(row)
        if all_dir is not None:
            render_single(
                row,
                encoder_names + decoder_names,
                all_dir / f"{safe_name(image_id)}.png",
                args.alpha,
                args.method,
            )

    for layer in layers:
        layer.remove()

    selected_rows = [r for r in rows if r["id"] in selected]
    method_label = args.method + (" (presence)" if args.target == "exist" else "")
    stem = out_path.stem
    if args.target == "exist" and not stem.endswith("_presence"):
        stem += "_presence"
    if encoder_names:
        render_figure(
            selected_rows,
            encoder_names,
            out_path.with_name(stem + "_encoder.png"),
            args.alpha,
            method_label,
        )
    if decoder_names:
        render_figure(
            selected_rows,
            decoder_names,
            out_path.with_name(stem + "_decoder.png"),
            args.alpha,
            method_label,
        )


if __name__ == "__main__":
    main()
