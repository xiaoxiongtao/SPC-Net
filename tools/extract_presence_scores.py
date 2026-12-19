"""Export per-image presence probabilities for the main model (5 seeds).

The per-image ``test_metrics.csv`` files produced by ``test.py`` do not store
the presence-branch scores, so the ROC panel needs a separate inference pass.
Run this with an environment that has torch installed:

    python tools/extract_presence_scores.py

Output: visualizations/figures/data/presence_scores.csv
Columns: split (internal_test / external), seed, id, score, label (1=plaque).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.transforms import collate_dataset_batch, default_eval_transform
from models import build_model
from utils import build_plaque_dataset

OUT = PROJECT_ROOT / "visualizations" / "figures" / "data" / "presence_scores.csv"
SEEDS = (42, 43, 44, 45, 46)
SPLITS = (("internal_test", "test", None), ("external", "external", "data/external"))


@torch.inference_mode()
def score_checkpoint(ckpt: Path, split: str, data_root: str | None):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(state.get("config") or {})
    if data_root:
        cfg.setdefault("data", {})["root"] = data_root
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["pretrained"] = False
    model = build_model(
        model_cfg.pop("name", "spc_net"), in_channels=1, out_channels=1, **model_cfg
    )
    model.load_state_dict(state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    data = cfg.get("data", {})
    dataset = build_plaque_dataset(
        split,
        cfg,
        image_size=tuple(data.get("image_size", (512, 512))),
        return_meta=True,
        transform=default_eval_transform(normalize=data.get("normalize", "none")),
    )
    loader = DataLoader(
        dataset, batch_size=8, shuffle=False, num_workers=0,
        collate_fn=collate_dataset_batch,
    )
    rows = []
    for batch in loader:
        out = model(batch["image"].to(device))
        scores = torch.sigmoid(out["exist"].float()).cpu().numpy().reshape(-1)
        labels = batch["presence"].cpu().numpy().reshape(-1)
        for meta, s, y in zip(batch["meta"], scores, labels):
            rows.append((meta["id"], float(s), int(y)))
    return rows


def main() -> None:
    records = []
    for seed in SEEDS:
        ckpt = PROJECT_ROOT / "experiments" / "spc_net" / f"seed_{seed}" / "best.pth"
        for name, split, data_root in SPLITS:
            for image_id, score, label in score_checkpoint(ckpt, split, data_root):
                records.append(
                    dict(split=name, seed=seed, id=image_id, score=score, label=label)
                )
    out = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(out)} rows)")


if __name__ == "__main__":
    main()
