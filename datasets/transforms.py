"""I/O and augmentation for carotid plaque ultrasound images.

Images are returned as float32 grayscale in ``[0, 1]`` and masks as uint8
``{0, 1}``.  Every transform takes and returns an ``(image, mask)`` pair, so
geometric augmentation stays consistent between the image and its mask.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Image / mask I/O
# ---------------------------------------------------------------------------


def read_ultrasound_image(path: str | Path, to_gray: bool = True) -> np.ndarray:
    """Read an ultrasound image as float32 grayscale in ``[0, 1]``."""
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            if to_gray:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    arr = arr.astype(np.float32)
    if arr.size and arr.max() > 1.0:
        if arr.max() <= 255.0:
            arr /= 255.0
        elif arr.max() <= 65535.0:
            arr /= 65535.0
        else:
            arr /= float(arr.max())
    return np.clip(arr, 0.0, 1.0)


def read_binary_mask(path: str | Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Read a PNG mask as uint8 ``{0, 1}``; returns zeros if the file is absent."""
    path = Path(path)
    if not path.exists():
        if shape is None:
            raise FileNotFoundError(path)
        return np.zeros(shape, dtype=np.uint8)

    arr = np.array(Image.open(path).convert("L"))
    mask = (arr > 127).astype(np.uint8)
    if shape is not None and mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def resize_letterbox(
    image: np.ndarray,
    mask: np.ndarray,
    target_h: int,
    target_w: int,
    mask_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Aspect-preserving resize + zero-pad to ``(target_h, target_w)``.

    ``r = min(target_h / H, target_w / W)``; bilinear for the image,
    nearest-neighbour for the mask, padding at the bottom/right.

    If nearest-neighbour resizing wipes out a very thin mask, we fall back to
    bilinear resizing + threshold 0.5 (reported in ``meta["mask_fallback"]``).
    """
    h, w = image.shape
    r = min(target_h / h, target_w / w)
    new_h = max(1, int(round(h * r)))
    new_w = max(1, int(round(w * r)))

    img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    fallback = False
    if mask_fallback and mask.sum() > 0 and m.sum() == 0:
        m = (
            cv2.resize(mask.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            > 0.5
        ).astype(np.uint8)
        fallback = True

    out_img = np.zeros((target_h, target_w), dtype=np.float32)
    out_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    out_img[:new_h, :new_w] = img
    out_mask[:new_h, :new_w] = m

    meta = {
        "scale": float(r),
        "resized_hw": (new_h, new_w),
        "target_hw": (target_h, target_w),
        "pad_tl": (0, 0),
        "mask_fallback": fallback,
    }
    return out_img, out_mask, meta


# ---------------------------------------------------------------------------
# Transforms.  Each transform takes (image, mask) and returns (image, mask).
# ---------------------------------------------------------------------------


class Compose:
    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image = image[:, ::-1]
            mask = mask[:, ::-1]
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class RandomAffine:
    """Rotation + isotropic scale + translation, same matrix for image/mask."""

    def __init__(
        self,
        degrees: float = 10.0,
        translate: tuple[float, float] = (0.05, 0.05),
        scale: tuple[float, float] = (0.9, 1.1),
        p: float = 0.5,
        border_mode: int = cv2.BORDER_REFLECT_101,
    ):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.p = p
        self.border_mode = border_mode

    def __call__(self, image, mask):
        if random.random() >= self.p:
            return image, mask
        h, w = image.shape
        angle = random.uniform(-self.degrees, self.degrees)
        s = random.uniform(*self.scale)
        tx = random.uniform(-self.translate[0], self.translate[0]) * w
        ty = random.uniform(-self.translate[1], self.translate[1]) * h

        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, s)
        m[0, 2] += tx
        m[1, 2] += ty

        img = cv2.warpAffine(
            image, m, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=self.border_mode, borderValue=0,
        )
        msk = cv2.warpAffine(
            mask, m, (w, h), flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        return img, msk


class RandomGamma:
    def __init__(self, gamma_range: tuple[float, float] = (0.8, 1.2), p: float = 0.3):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            gamma = random.uniform(*self.gamma_range)
            image = np.clip(np.power(np.clip(image, 1e-6, 1.0), gamma), 0.0, 1.0)
        return image, mask


class RandomBrightnessContrast:
    def __init__(
        self,
        brightness: float = 0.1,
        contrast: float = 0.1,
        p: float = 0.3,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            bias = random.uniform(-self.brightness, self.brightness)
            image = np.clip((image - 0.5) * factor + 0.5 + bias, 0.0, 1.0)
        return image, mask


class GaussianNoise:
    def __init__(self, std: float = 0.02, p: float = 0.2):
        self.std = std
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image = np.clip(image + np.random.normal(0.0, self.std, image.shape), 0.0, 1.0)
        return image, mask


class SpeckleNoise:
    """Multiplicative speckle: ``x * (1 + sigma * N(0, 1))``."""

    def __init__(self, sigma: float = 0.05, p: float = 0.2):
        self.sigma = sigma
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            noise = np.random.normal(0.0, self.sigma, image.shape)
            image = np.clip(image * (1.0 + noise), 0.0, 1.0)
        return image, mask


class GaussianBlur:
    def __init__(self, ksize: int = 3, p: float = 0.1):
        self.ksize = ksize if ksize % 2 == 1 else ksize + 1
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image = cv2.GaussianBlur(image, (self.ksize, self.ksize), 0)
        return image, mask


class Normalize:
    """Image-only normalization.

    Modes: ``none`` (keep ``[0, 1]``), ``minmax`` (per image), ``zscore``
    (per image) and ``fixed`` (constants ``mean``/``std``).
    """

    def __init__(self, mode: str = "none", mean: float = 0.5, std: float = 0.25):
        if mode not in {"none", "minmax", "zscore", "fixed"}:
            raise ValueError(mode)
        self.mode = mode
        self.mean = mean
        self.std = std

    def __call__(self, image, mask):
        if self.mode == "none":
            return image, mask
        if self.mode == "minmax":
            lo, hi = float(image.min()), float(image.max())
            image = (image - lo) / (hi - lo + 1e-6)
        elif self.mode == "zscore":
            image = (image - float(image.mean())) / (float(image.std()) + 1e-6)
        else:
            image = (image - self.mean) / (self.std + 1e-6)
        return image.astype(np.float32), mask


class ToTensor:
    def __call__(self, image, mask):
        image = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0)
        mask = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        return image, mask


# ---------------------------------------------------------------------------
# Default transform factories
# ---------------------------------------------------------------------------


def default_train_transform() -> Compose:
    """Augmentation for longitudinal carotid plaque images.

    Plaques are elongated along the vessel, so vertical flips are unsafe;
    mild rotation plus horizontal flip preserve anatomy.
    """
    return Compose(
        [
            RandomHorizontalFlip(0.5),
            RandomAffine(degrees=10.0, translate=(0.05, 0.05), scale=(0.9, 1.1), p=0.5),
            RandomGamma((0.8, 1.2), p=0.3),
            RandomBrightnessContrast(0.1, 0.1, p=0.3),
            GaussianNoise(0.02, p=0.2),
            SpeckleNoise(0.05, p=0.2),
            GaussianBlur(3, p=0.1),
            ToTensor(),
        ]
    )


def default_eval_transform(normalize: str = "none") -> Compose:
    transforms: list[Callable] = []
    if normalize != "none":
        transforms.append(Normalize(normalize))
    transforms.append(ToTensor())
    return Compose(transforms)


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def collate_dataset_batch(batch: Iterable[dict]) -> dict:
    """Collate dataset samples, keeping ``meta`` as a list of dicts."""
    batch = list(batch)
    out: dict = {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "presence": torch.stack([b["presence"] for b in batch]),
    }
    if "meta" in batch[0]:
        out["meta"] = [b["meta"] for b in batch]
    return out


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
