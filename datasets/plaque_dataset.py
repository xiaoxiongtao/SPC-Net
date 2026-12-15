"""Carotid plaque segmentation dataset (Ar-PlaqSegm1 and external sets).

Official layout::

    Ar-PlaqSegm1/
    ├── train/<id>.png, <id>_labeled.png   # 493 pairs: training
    └── test/<id>.png,  <id>_labeled.png   # 48 pairs: validation / test

The official ``test`` folder is used as the validation set during training;
different random seeds replace the previous k-fold protocol.  External data
can either follow the same ``test/`` layout or be a flat folder of
``<id>.png`` / ``<id>_labeled.png`` pairs; use ``split="external"`` for the
flat folder.

Notes
-----
* Ar-PlaqSegm1 has 541 pairs: 493 train / 48 test; 37% of the images contain
  no plaque (empty mask).  ``presence`` is provided as an auxiliary label;
  empty masks must not be passed to a plain Dice loss without special handling.
* One test image (``544 .png``) has no mask file.  By default it is treated as
  plaque-free (all-zero mask); set ``missing_mask="skip"`` to drop it.
* Images are 800 x 800 and are aspect-preserving letterboxed to the network
  input size (default 512 x 512).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .transforms import (
        Compose,
        default_eval_transform,
        default_train_transform,
        read_binary_mask,
        read_ultrasound_image,
        resize_letterbox,
    )
except ImportError:  # pragma: no cover - direct script execution
    from transforms import (  # type: ignore
        Compose,
        default_eval_transform,
        default_train_transform,
        read_binary_mask,
        read_ultrasound_image,
        resize_letterbox,
    )

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "Ar-PlaqSegm1"

MASK_SUFFIX = "_labeled.png"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class PlaqueDataset(Dataset):
    """Carotid plaque segmentation.

    Parameters
    ----------
    split
        ``"train"``: the official 493-image training folder.
        ``"val"`` / ``"test"``: the official 48-image test folder; both names
        refer to the same data, because the test split is used for validation
        during training.  ``"external"``: a flat folder of image/mask pairs
        under ``root``.  ``"all"``: every pair under ``train/`` and ``test/``.
    image_size
        Network input size ``(height, width)``; the image is letterboxed.
    missing_mask
        ``"zero"`` (treat as plaque-free) or ``"skip"``.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        transform: Compose | None = None,
        normalize: str = "none",
        missing_mask: str = "zero",
        exclude_empty: bool = False,
        return_meta: bool = False,
    ) -> None:
        self.root = Path(root) if root is not None else DEFAULT_ROOT
        self.split = split
        self.image_size = tuple(image_size)
        self.return_meta = return_meta
        if missing_mask not in {"zero", "skip"}:
            raise ValueError("missing_mask must be 'zero' or 'skip'")
        self.missing_mask = missing_mask
        self.exclude_empty = bool(exclude_empty)

        train_records = self._discover(self.root / "train", source="train")
        test_records = self._discover(self.root / "test", source="test")

        if split == "train":
            self.records = train_records
            if not self.records:
                raise RuntimeError(f"No plaque pairs found under {self.root / 'train'}")
        elif split in {"val", "test"}:
            self.records = test_records
            if not self.records:
                raise RuntimeError(
                    f"No plaque pairs found under {self.root / 'test'}. "
                    "For a flat external folder use --split external."
                )
        elif split == "external":
            self.records = self._discover(self.root, source="external")
            if not self.records:
                raise RuntimeError(f"No plaque pairs found under {self.root}")
        elif split == "all":
            self.records = train_records + test_records
            if not self.records:
                self.records = self._discover(self.root, source="external")
            if not self.records:
                raise RuntimeError(f"No plaque pairs found under {self.root}")
        else:
            raise ValueError(f"Unknown split: {split}")

        # Ablation "positive-only training": keep only images with a non-empty
        # train mask.  Validation/test always keep the full 24 positive +
        # 24 negative set, so dice_neg/FP remain measurable.
        if split == "train" and self.exclude_empty:
            self.records = [r for r in self.records if self._has_positive_mask(r)]
            if not self.records:
                raise RuntimeError(
                    "exclude_empty=True removed all training samples under "
                    f"{self.root / 'train'}"
                )

        self.indices = list(range(len(self.records)))

        if transform is None:
            transform = (
                default_train_transform()
                if split == "train"
                else default_eval_transform(normalize=normalize)
            )
        self.transform = transform
        self.normalize = normalize

    # ------------------------------------------------------------------
    def _discover(self, folder: Path, source: str) -> list[dict]:
        if not folder.is_dir():
            return []
        records: list[dict] = []
        seen: set[str] = set()
        # External centres often deliver JPEG rather than PNG; accept common
        # image suffixes and prefer a PNG if several files share one stem.
        candidates = sorted(
            (
                p
                for p in folder.iterdir()
                if p.is_file()
                and not p.name.endswith(MASK_SUFFIX)
                and p.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda p: (p.stem, p.suffix.lower() != ".png", p.name),
        )
        for img_path in candidates:
            if img_path.stem in seen:
                continue
            seen.add(img_path.stem)
            msk_path = folder / (img_path.stem + MASK_SUFFIX)
            has_mask = msk_path.exists()
            if not has_mask and self.missing_mask == "skip":
                continue
            records.append(
                {
                    "id": img_path.stem,
                    "source": source,
                    "image": img_path,
                    "mask": msk_path if has_mask else None,
                    "has_mask": has_mask,
                }
            )
        return records

    def _has_positive_mask(self, rec: dict) -> bool:
        if rec["mask"] is None:
            return False
        return bool(read_binary_mask(rec["mask"]).sum() > 0)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        rec = self.records[self.indices[index]]
        image = read_ultrasound_image(rec["image"], to_gray=True)
        orig_hw = image.shape
        if rec["mask"] is None:
            mask = np.zeros(image.shape, dtype=np.uint8)
        else:
            mask = read_binary_mask(rec["mask"], shape=image.shape)
        presence = torch.tensor(float(mask.sum() > 0), dtype=torch.float32)

        image, mask, resize_meta = resize_letterbox(
            image, mask, target_h=self.image_size[0], target_w=self.image_size[1]
        )
        image, mask = self.transform(image, mask)

        out = {"image": image, "mask": mask, "presence": presence}
        if self.return_meta:
            out["meta"] = {
                "id": rec["id"],
                "source": rec["source"],
                "has_mask": rec["has_mask"],
                "original_hw": orig_hw,
                **resize_meta,
            }
        return out

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "split": self.split,
            "n_total_official_train": len(self._discover(self.root / "train", "train")),
            "n_total_official_test": len(self._discover(self.root / "test", "test")),
            "n_selected": len(self.indices),
            "n_with_mask_file_selected": sum(
                1 for i in self.indices if self.records[i]["has_mask"]
            ),
            "missing_mask_policy": self.missing_mask,
            "exclude_empty": self.exclude_empty,
            "image_size": self.image_size,
        }


if __name__ == "__main__":
    for split in ("train", "val", "test", "all"):
        ds = PlaqueDataset(split=split, return_meta=True)
        print(ds.summary())
        s = ds[0]
        print(
            split,
            "sample:", s["image"].shape, float(s["mask"].sum()),
            float(s["presence"]), s["meta"]["id"],
        )
