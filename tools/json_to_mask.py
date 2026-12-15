"""Convert polygon annotations in ``data/external`` to binary mask PNGs.

For every image ``<id>.<ext>`` the matching annotation is ``<id>.json``: a
list of shapes whose ``content`` field holds the polygon vertices in original
image pixel coordinates.  All polygons of an image are rasterised into one
uint8 ``{0, 255}`` PNG named ``<id>_labeled.png`` -- the same convention as
``data/Ar-PlaqSegm1/<id>_labeled.png`` (read as binary by
``datasets.transforms.read_binary_mask``).

An image with no JSON annotation is plaque-free and receives an all-zero
(black) mask under the same name.

The annotation tool marks most polygons ``"visibility": false``; that is a
display flag, not a statement about the plaque, so hidden polygons are still
rasterised.  Pass ``--skip-invisible`` to ignore them instead.

Usage::

    # masks written next to the images in data/external
    python -I tools/json_to_mask.py

    # also write <id>.png copies so PlaqueDataset(split="external") finds the
    # folder (that loader globs *.png only)
    python -I tools/json_to_mask.py --export-png-images

    # preview without writing anything
    python -I tools/json_to_mask.py --dry-run

    python -I tools/json_to_mask.py                       # 在 data/external 下生成 mask
    python -I tools/json_to_mask.py --overwrite           # 重新生成已有 mask（默认跳过已存在的）
    python -I tools/json_to_mask.py --dry-run             # 只看统计，不写文件
    python -I tools/json_to_mask.py --export-png-images   # 同时导出 {id}.png 图片副本
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "external"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------
def _natural_key(path: Path) -> tuple[int, float | str]:
    """Sort ``1, 2, 10, ...`` numerically and anything else by name."""
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.stem)


def _iter_shapes(data) -> list[dict]:
    """Return the shape dicts of a JSON annotation, whatever its wrapper."""
    if isinstance(data, dict):
        data = data.get("shapes") or data.get("annotations") or []
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON list of shapes, got {type(data).__name__}")
    return [shape for shape in data if isinstance(shape, dict)]


def _shape_points(shape: dict) -> list[tuple[float, float]]:
    """Extract polygon vertices from one shape (x/y dicts or labelme points)."""
    raw = shape.get("content")
    if raw is None:
        raw = shape.get("points")
    if not isinstance(raw, list):
        return []

    points: list[tuple[float, float]] = []
    for point in raw:
        if isinstance(point, dict) and "x" in point and "y" in point:
            x, y = point["x"], point["y"]
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            x, y = point[0], point[1]
        else:
            continue
        points.append((float(x), float(y)))
    return points


def load_polygons(json_path: Path, skip_invisible: bool = False) -> tuple[list[list[tuple[float, float]]], dict]:
    """Load usable polygons and visibility statistics from one JSON file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    polygons: list[list[tuple[float, float]]] = []
    stats = {"polygons": 0, "invisible_skipped": 0, "degenerate_skipped": 0}

    for shape in _iter_shapes(data):
        visible = shape.get("labels", {}).get("visibility", True)
        if skip_invisible and visible is False:
            stats["invisible_skipped"] += 1
            continue
        points = _shape_points(shape)
        if len(points) < 3:
            stats["degenerate_skipped"] += 1
            continue
        polygons.append(points)
        stats["polygons"] += 1
    return polygons, stats


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------
def rasterize(polygons: list[list[tuple[float, float]]], size: tuple[int, int]) -> Image.Image:
    """Draw polygons filled white (255) on a black (0) ``L``-mode image."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for points in polygons:
        draw.polygon([(round(x), round(y)) for x, y in points], fill=255)
    return mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder with images and <id>.json annotations (default: data/external)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where to write masks (default: --data-dir)")
    parser.add_argument("--suffix", default="_labeled",
                        help="mask filename suffix before .png (default: _labeled)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite masks that already exist (default: skip them)")
    parser.add_argument("--skip-invisible", action="store_true",
                        help="ignore polygons whose labels.visibility is false")
    parser.add_argument("--export-png-images", action="store_true",
                        help="also save <id>.png copies of the images, for PlaqueDataset(split='external')")
    parser.add_argument("--dry-run", action="store_true", help="report what would happen without writing files")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir: Path = args.data_dir
    out_dir: Path = args.out_dir or data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"data dir not found: {data_dir}")
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (p for p in data_dir.iterdir()
         if p.suffix.lower() in IMAGE_SUFFIXES and not p.stem.endswith(args.suffix)),
        key=_natural_key,
    )
    if not images:
        raise SystemExit(f"no images found in {data_dir}")

    image_stems = {p.stem for p in images}
    stats = {
        "with_json": 0, "without_json": 0, "positive": 0, "empty": 0,
        "written": 0, "skipped_existing": 0, "images_exported": 0,
        "polygons": 0, "invisible_skipped": 0, "degenerate_skipped": 0,
    }
    errors: list[str] = []

    for image_path in images:
        stem = image_path.stem
        json_path = data_dir / f"{stem}.json"
        mask_path = out_dir / f"{stem}{args.suffix}.png"

        stats["with_json" if json_path.exists() else "without_json"] += 1

        if not args.overwrite and mask_path.exists():
            stats["skipped_existing"] += 1
            continue

        try:
            with Image.open(image_path) as image:
                size = image.size  # (width, height)
                if args.export_png_images:
                    png_path = out_dir / f"{stem}.png"
                    if args.overwrite or not png_path.exists():
                        if not args.dry_run:
                            image.convert("RGB").save(png_path, format="PNG")
                        stats["images_exported"] += 1

            if json_path.exists():
                polygons, shape_stats = load_polygons(json_path, args.skip_invisible)
                stats["polygons"] += shape_stats["polygons"]
                stats["invisible_skipped"] += shape_stats["invisible_skipped"]
                stats["degenerate_skipped"] += shape_stats["degenerate_skipped"]
                if shape_stats["degenerate_skipped"]:
                    print(f"[warn] {json_path.name}: {shape_stats['degenerate_skipped']} shape(s) with <3 points skipped")
            else:
                polygons = []

            mask = rasterize(polygons, size)
            has_plaque = mask.getbbox() is not None
            stats["positive" if has_plaque else "empty"] += 1

            if not args.dry_run:
                mask.save(mask_path, format="PNG")
            stats["written"] += 1
        except Exception as exc:  # keep going; report every bad file at the end
            errors.append(f"{image_path.name}: {exc}")

    orphans = [p.stem for p in sorted(
        (p for p in data_dir.glob("*.json") if p.stem not in image_stems), key=_natural_key)]
    for stem in orphans:
        errors.append(f"{stem}.json: no matching image")

    verb = "would write" if args.dry_run else "wrote"
    print(f"images: {len(images)}  with JSON: {stats['with_json']}  without JSON: {stats['without_json']}")
    print(f"{verb} {stats['written']} mask(s) -> {out_dir}  (positive: {stats['positive']}, empty: {stats['empty']})")
    print(f"polygons rasterised: {stats['polygons']}  invisible skipped: {stats['invisible_skipped']}  "
          f"degenerate skipped: {stats['degenerate_skipped']}")
    if stats["skipped_existing"]:
        print(f"kept {stats['skipped_existing']} existing mask(s); pass --overwrite to regenerate")
    if args.export_png_images:
        print(f"{verb} {stats['images_exported']} image copy/copies as .png")
    if errors:
        print("\nerrors:")
        for message in errors:
            print(f"  [error] {message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
