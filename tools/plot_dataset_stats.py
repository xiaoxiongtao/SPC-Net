"""Dataset statistics figure + summary for the dataset section.

Reads ground-truth masks directly from:
  data/Ar-PlaqSegm1/train  (official train, n=493)
  data/Ar-PlaqSegm1/test   (official test,  n=48)
  data/external            (external validation set, n=66)

Outputs:
  visualizations/figures/fig_dataset_stats.png / .pdf
  visualizations/figures/data/dataset_stats.csv
  DATASET_STATS.md

Usage:
    python tools/plot_dataset_stats.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "visualizations" / "figures"
DATA_DIR = FIG_DIR / "data"
MIN_COMPONENT_PX = 100  # ignore tiny annotation specks when counting plaque regions

# Vivid, colour-blind-checked palette (light surface).
RED = "#E63946"        # positive images (panel a)
BLUE = "#3A86FF"       # plaque-free images (panel a)
VIOLET = "#8B5CF6"     # train (panel b)
ORANGE = "#F28C28"     # test (panel b)
TEAL = "#00A88F"       # external (panel b)
# Plaque-count categories in panel c: 0 / 1 / 2 / >=3 (all-pairs validated).
REGION_COLORS = [BLUE, ORANGE, TEAL, RED]

INK = "#1a1a1a"
INK2 = "#5f5c56"
GRID = "#e7e5e0"
AXIS = "#c2bfb8"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SPLITS = [
    dict(key="train", label="Official\ntrain", short="Official train",
         root=ROOT / "data" / "Ar-PlaqSegm1" / "train", kind="official"),
    dict(key="test", label="Official\ntest", short="Official test",
         root=ROOT / "data" / "Ar-PlaqSegm1" / "test", kind="official"),
    dict(key="external", label="External", short="External validation",
         root=ROOT / "data" / "external", kind="external"),
]


def _discover(spec: dict) -> list[tuple[Path, Path | None]]:
    root = spec["root"]
    pairs: list[tuple[Path, Path | None]] = []
    if spec["kind"] == "official":
        images = sorted(
            p for p in root.glob("*.png") if not p.stem.strip().endswith("_labeled")
        )
        for img in images:
            stem = img.stem.strip()
            lab = root / f"{stem}_labeled.png"
            pairs.append((img, lab if lab.exists() else None))
    else:
        images = sorted(
            p for p in root.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and not p.stem.endswith("_labeled")
        )
        for img in images:
            lab = root / f"{img.stem}_labeled.png"
            pairs.append((img, lab if lab.exists() else None))
    return pairs


def _load_mask(label: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if label is None:
        return np.zeros(shape, dtype=bool)
    arr = np.array(Image.open(label).convert("L"))
    if arr.shape != shape:
        raise ValueError(f"Mask/image size mismatch: {label} {arr.shape} vs {shape}")
    return arr > 127


def collect():
    rows, per_image = [], []
    for spec in SPLITS:
        pairs = _discover(spec)
        areas, counts = [], []
        n_pos = n_neg = 0
        sizes = set()
        for img, lab in pairs:
            with Image.open(img) as im:
                w, h = im.size
            sizes.add((w, h))
            mask = _load_mask(lab, (h, w))
            if mask.any():
                n_pos += 1
                ratio = float(mask.mean() * 100.0)
                # 8-connectivity; ignore annotation specks < 100 px (1-28 px
                # dots would otherwise create fake extra "regions").
                cc_map, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
                cc_sizes = np.bincount(cc_map.ravel())[1:]
                n_cc = int((cc_sizes >= MIN_COMPONENT_PX).sum())
                areas.append(ratio)
                counts.append(max(n_cc, 1))
                per_image.append(dict(
                    split=spec["key"], image=img.name, area_ratio_pct=ratio,
                    n_regions=int(n_cc),
                ))
            else:
                n_neg += 1
        areas_arr = np.asarray(areas, dtype=float)
        q = np.percentile(areas_arr, [0, 25, 50, 75, 100])
        n_reg = np.asarray(counts, dtype=int)
        row = dict(
            split=spec["key"],
            name=spec["short"],
            n_images=len(pairs),
            n_positive=n_pos,
            n_negative=n_neg,
            positive_pct=100.0 * n_pos / len(pairs),
            negative_pct=100.0 * n_neg / len(pairs),
            area_min=q[0], area_q1=q[1], area_median=q[2],
            area_q3=q[3], area_max=q[4], area_mean=float(areas_arr.mean()),
            n_single=int((n_reg == 1).sum()),
            n_two=int((n_reg == 2).sum()),
            n_three_plus=int((n_reg >= 3).sum()),
            pct_single=100.0 * (n_reg == 1).sum() / n_pos,
            pct_two=100.0 * (n_reg == 2).sum() / n_pos,
            pct_three_plus=100.0 * (n_reg >= 3).sum() / n_pos,
            # Plaque-count categories over ALL images (including plaque-free).
            pct_zero_all=100.0 * n_neg / len(pairs),
            pct_one_all=100.0 * (n_reg == 1).sum() / len(pairs),
            pct_two_all=100.0 * (n_reg == 2).sum() / len(pairs),
            pct_three_plus_all=100.0 * (n_reg >= 3).sum() / len(pairs),
            n_distinct_sizes=len(sizes),
        )
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(per_image)


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------
def panel_a(ax, stats):
    y = np.arange(len(stats))[::-1]
    pos_pct = stats["positive_pct"].to_numpy()
    neg_pct = stats["negative_pct"].to_numpy()
    pos_n = stats["n_positive"].to_numpy()
    neg_n = stats["n_negative"].to_numpy()
    h = 0.56
    ax.barh(y, pos_pct, height=h, color=RED, edgecolor="white",
            linewidth=1.5, label="Plaque (positive)", zorder=2)
    ax.barh(y, neg_pct, left=pos_pct, height=h, color=BLUE,
            edgecolor="white", linewidth=1.5, label="Plaque-free (negative)",
            zorder=2)
    for yi, pp, np_, pn, nn, n in zip(y, pos_pct, neg_pct, pos_n, neg_n,
                                      stats["n_images"]):
        ax.text(pp / 2, yi, f"{pn} ({pp:.1f}%)", ha="center", va="center",
                color="white", fontsize=7.6, fontweight="bold", zorder=3)
        ax.text(pp + np_ / 2, yi, f"{nn} ({np_:.1f}%)",
                ha="center", va="center", color="white", fontsize=7.6,
                fontweight="bold", zorder=3)
    labels = [f"{lab}\n(n={n})" for lab, n in zip(
        ["Official train", "Official test", "External"], stats["n_images"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, len(stats) - 0.15)
    ax.set_xlabel("Proportion of images (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, handlelength=1.1, columnspacing=1.0,
              handletextpad=0.4, fontsize=7.4)
    ax.set_title("(c) Dataset composition", color=INK, pad=8)


def panel_b(ax, per_image):
    keys = ["train", "test", "external"]
    colors = [VIOLET, ORANGE, TEAL]
    fills = ["#EDE6FE", "#FCEBD9", "#D6F2EE"]
    labels = ["Train\n(n={})", "Test\n(n={})", "External\n(n={})"]
    rng = np.random.default_rng(11)
    for pos, (key, color, fill, lab) in enumerate(zip(keys, colors, fills, labels), start=1):
        vals = per_image.loc[per_image["split"] == key, "area_ratio_pct"].to_numpy()
        ax.boxplot(
            vals, positions=[pos], widths=0.52, patch_artist=True,
            showfliers=False, showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white",
                           markeredgecolor=color, markersize=3.2,
                           markeredgewidth=0.8),
            medianprops=dict(color=color, linewidth=1.3),
            whiskerprops=dict(color=color, linewidth=0.9),
            capprops=dict(color=color, linewidth=0.9),
            boxprops=dict(facecolor=fill, edgecolor=color, linewidth=1.0),
        )
        xj = pos + rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(xj, vals, s=8 if len(vals) > 100 else 12, color=color,
                   alpha=0.42 if len(vals) > 100 else 0.62, linewidths=0,
                   zorder=3)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([
            f"Train\n(n={len(per_image[per_image['split']=='train'])})",
            f"Test\n(n={len(per_image[per_image['split']=='test'])})",
            f"External\n(n={len(per_image[per_image['split']=='external'])})",
        ])
    ax.set_yscale("log")
    ax.set_ylim(0.05, 12)
    ax.set_yticks([0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel("Plaque area ratio (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.set_title("(d) Plaque area ratio", color=INK, pad=8)


def panel_c(ax, stats):
    keys = ["train", "test", "external"]
    x_labels = ["Train", "Test", "External"]
    x = np.arange(len(keys))
    width = 0.18
    gap = 0.025
    spacing = width + gap
    offsets = [-1.5 * spacing, -0.5 * spacing, 0.5 * spacing, 1.5 * spacing]
    cols = ["pct_zero_all", "pct_one_all", "pct_two_all", "pct_three_plus_all"]
    names = ["0 (plaque-free)", "1 plaque", "2 plaques", "≥3 plaques"]
    for off, col, color, name in zip(offsets, cols, REGION_COLORS, names):
        vals = [float(stats.loc[stats["split"] == k, col].iloc[0]) for k in keys]
        bars = ax.bar(x + off, vals, width=width, color=color,
                      edgecolor="white", linewidth=0.8, label=name, zorder=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("All images (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]  # ncol=2 fills column-major; display rows 0,1 / 2,>=3
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, handlelength=0.9, columnspacing=0.9,
              handletextpad=0.35, fontsize=7.0, borderaxespad=0.0)
    ax.set_title("(e) Number of plaques per image", color=INK, pad=8)


def make_figure(stats, per_image):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.15),
        gridspec_kw=dict(width_ratios=[1.08, 0.95, 1.05],
                         wspace=0.48, left=0.105, right=0.985,
                         top=0.85, bottom=0.25),
    )
    panel_a(axes[0], stats)
    panel_b(axes[1], per_image)
    panel_c(axes[2], stats)
    fig.text(
        0.01, 0.012,
        "(b) Box: median and interquartile range; diamond: mean; each point is one positive image "
        "(log scale).\n(c) All images (including plaque-free) grouped by plaque count "
        "(0, 1, 2, ≥3 connected regions; 8-connectivity, components < 100 px ignored).",
        fontsize=6.4, color=INK2,
    )
    fig.savefig(FIG_DIR / "fig_dataset_stats.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_dataset_stats.pdf")
    plt.close(fig)


def write_markdown(stats: pd.DataFrame):
    def row(s, key):
        return stats.loc[stats["split"] == key].iloc[0]

    lines = [
        "# 数据集统计（由 `tools/plot_dataset_stats.py` 从 GT 掩码直接计算）",
        "",
        "图：`visualizations/figures/fig_dataset_stats.png` / `.pdf`；",
        "逐图统计：`visualizations/figures/data/dataset_stats.csv`。",
        "",
        "## 1. 组成",
        "",
        "| 子集 | 图像数 | 阳性 | 阴性 | 阳性比例 | 分辨率 |",
        "|---|---|---|---|---|---|",
    ]
    for key, name, res in [
        ("train", "Official train (Ar-PlaqSegm1)", "800×800"),
        ("test", "Official test (Ar-PlaqSegm1)", "800×800"),
        ("external", "External validation", "56 种裁剪尺寸"),
    ]:
        r = row(stats, key)
        lines.append(
            f"| {name} | {int(r['n_images'])} | {int(r['n_positive'])} | "
            f"{int(r['n_negative'])} | {r['positive_pct']:.1f}% | {res} |"
        )
    lines += [
        "",
        "> Official test 中 `544 .png` 无有效标注，与评估约定一致按无斑块处理。",
        "> External 的构成：1–50 混合批 40 张（32 阳性 + 8 阴性），51–87 全阴批 26 张（0 阳性 + 26 阴性）。",
        "> 4 对 train/test 重复阳性图（520/525/526/530）仍保留在统计中，未做去重。",
        "",
        "## 2. 阳性图斑块面积比（mask 像素 / 图像像素，%）",
        "",
        "| 子集 | n | Min | Q1 | Median | Q3 | Max | Mean |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, name in [("train", "Official train"), ("test", "Official test"),
                      ("external", "External")]:
        r = row(stats, key)
        lines.append(
            f"| {name} | {int(r['n_positive'])} | {r['area_min']:.2f} | "
            f"{r['area_q1']:.2f} | {r['area_median']:.2f} | {r['area_q3']:.2f} | "
            f"{r['area_max']:.2f} | {r['area_mean']:.2f} |"
        )
    lines += [
        "",
        "## 3. 每张图的斑块数量（含无斑块图，占该子集全部图像的比例）",
        "",
        "> 定义：0 = 无斑块（GT 掩码为空）；阳性图按 GT 掩码 8 邻域连通区域计数，忽略 <100 px 的"
        "标注噪点（例如 test/528 的 28 px、external/43 与 44 的 1–2 px 小点不算斑块）。"
        "External 的统计与原始 JSON 多边形个数完全一致。",
        "",
        "| 子集 | 0（无斑块） | 1 个 | 2 个 | ≥3 个 |",
        "|---|---|---|---|---|",
    ]
    for key, name in [("train", "Official train"), ("test", "Official test"),
                      ("external", "External")]:
        r = row(stats, key)
        n = int(r["n_images"])
        n_zero = int(r["n_negative"])
        n_one = int(r["n_single"])
        n_two = int(r["n_two"])
        n_multi = int(r["n_three_plus"])
        lines.append(
            f"| {name} (n={n}) | {n_zero} ({r['pct_zero_all']:.1f}%) | "
            f"{n_one} ({r['pct_one_all']:.1f}%) | "
            f"{n_two} ({r['pct_two_all']:.1f}%) | "
            f"{n_multi} ({r['pct_three_plus_all']:.1f}%) |"
        )
    lines += [
        "",
        "阳性图内部的分布（分母为阳性图数）：",
        "",
        "| 子集 | 1 个 | 2 个 | ≥3 个 |",
        "|---|---|---|---|",
    ]
    for key, name in [("train", "Official train"), ("test", "Official test"),
                      ("external", "External")]:
        r = row(stats, key)
        lines.append(
            f"| {name} | {int(r['n_single'])} ({r['pct_single']:.1f}%) | "
            f"{int(r['n_two'])} ({r['pct_two']:.1f}%) | "
            f"{int(r['n_three_plus'])} ({r['pct_three_plus']:.1f}%) |"
        )
    lines += [
        "",
        "## 建议图注（英文）",
        "",
        "> **Fig. X. Dataset statistics.** (a) Composition of the official training, "
        "official test, and external validation sets; positive (plaque) and plaque-free "
        "image counts with percentages are shown inside each bar. (b) Distribution of "
        "the plaque area ratio (plaque mask area divided by image area, %) over positive "
        "images (log scale); boxes denote the median and interquartile range, diamonds "
        "denote the mean, and each point represents one image. (c) Percentage of all "
        "images (including plaque-free) containing 0, 1, 2, or ≥3 connected plaque "
        "regions (8-connectivity; annotation specks below 100 px are ignored).",
        "",
    ]
    (ROOT / "DATASET_STATS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stats, per_image = collect()
    stats.to_csv(DATA_DIR / "dataset_stats.csv", index=False)
    per_image.to_csv(DATA_DIR / "dataset_per_image.csv", index=False)
    make_figure(stats, per_image)
    write_markdown(stats)
    print(stats.to_string(index=False))
    print("saved:", FIG_DIR / "fig_dataset_stats.png", "and DATASET_STATS.md")


if __name__ == "__main__":
    main()
