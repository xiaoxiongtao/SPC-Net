"""Draft figure 6: quantitative analysis panels.

(a) Per-image Dice distributions on the official test set and the external
    validation set, split into positive / negative images, for the main model
    and the strongest baselines.  Each point is one image, averaged over the
    5 training seeds (the box shows median / IQR).
(b) Presence-branch ROC curves on the official test set vs the external set
    (5 seeds, mean curve +- 1 SD band).
(c) Positive vs negative Dice trade-off on the official test set for the main
    model, the clean single-factor ablations and the 12 valid
    baselines.  On the balanced 24/24 official test set, overall Dice is
    (Dice_pos + Dice_neg) / 2, so the light diagonal lines are iso-overall-Dice
    contours.

Usage:
    python tools/plot_fig6.py
Outputs:
    visualizations/figures/fig6_a.png, fig6_b.png, fig6_c.png, fig6_combined.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "visualizations" / "figures"
DATA_DIR = FIG_DIR / "data"

# Vivid qualitative palette; the 4-color scatter set (#E63946, #00A88F, #F28C28,
# #8B5CF6) and the 2-color ROC pair (#E63946, #3A86FF) pass all colour-blind
# separation checks; the 5-color box set passes the adjacent-pair checks and
# every box carries a visible x-axis label (so colour is never the only cue).
RED = "#BF2F29"
ORANGE = "#B35E23"
TEAL = "#307C3F"
BLUE = "#227495"
MAGENTA = "#356AB6"
VIOLET = "#864F9D"
INK = "#1a1a1a"
INK2 = "#5f5c56"
GRID = "#e7e5e0"
AXIS = "#c2bfb8"
GRAY = "#8F8B84"
GRAY_FILL = "#EAE7E1"
BLUE_FILL = "#dbe7f2"
RED_FILL = "#fbe0e2"
ORANGE_FILL = "#fcebd9"
TEAL_FILL = "#d6f2ee"
BLUE_FILL2 = "#dce9ff"
MAGENTA_FILL = "#fbe0ee"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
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

# ---------------------------------------------------------------------------
# (a) per-image Dice distributions
# ---------------------------------------------------------------------------
A_MODELS = [
    ("ours", "Ours"),
    ("resnet152_unet", "ResNet152"),
    ("convnext_unet", "ConvNeXt"),
    ("plain_unet", "U-Net"),
    ("unetpp", "UNet++"),
]
A_COLORS = {
    "ours": (RED, RED_FILL),
    "resnet152_unet": (ORANGE, ORANGE_FILL),
    "convnext_unet": (TEAL, TEAL_FILL),
    "plain_unet": (BLUE, BLUE_FILL2),
    "unetpp": (MAGENTA, MAGENTA_FILL),
}
A_MODEL_DIRS_INTERNAL = {
    "ours": "experiments/spc_net",
    "resnet152_unet": "experiments/baselines/resnet152_unet",
    "convnext_unet": "experiments/baselines/convnext_unet",
    "plain_unet": "experiments/baselines/plain_unet",
    "unetpp": "experiments/baselines/unetpp",
}
A_MODEL_DIRS_EXTERNAL = {
    "ours": "experiments/external_eval/spc_net",
    "resnet152_unet": "experiments/external_eval/resnet152_unet",
    "convnext_unet": "experiments/external_eval/convnext_unet",
    "plain_unet": "experiments/external_eval/plain_unet",
    "unetpp": "experiments/external_eval/unetpp",
}


def _per_image(metrics_paths, positive_from_dice_pos=True):
    frames = []
    for p in metrics_paths:
        df = pd.read_csv(p)
        df["_src"] = str(p)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    rows = []
    for image_id, g in all_df.groupby("id"):
        if positive_from_dice_pos:
            positive = bool(g["dice_pos"].notna().any())
        else:
            positive = bool((g["tp"].fillna(0) + g["fn"].fillna(0)).sum() > 0)
        rows.append(
            dict(
                id=image_id,
                positive=positive,
                dice=float(g["dice"].mean()),
                n_seed=int(g["dice"].notna().sum()),
            )
        )
    return pd.DataFrame(rows)


def load_panel_a_data():
    data = {"official": {}, "external": {}}
    for key, _ in A_MODELS:
        root = ROOT / A_MODEL_DIRS_INTERNAL[key]
        paths = sorted(root.glob("seed_*/eval/test/test_metrics.csv"))
        data["official"][key] = _per_image(paths, positive_from_dice_pos=True)
        root = ROOT / A_MODEL_DIRS_EXTERNAL[key]
        paths = sorted(root.glob("seed_*/test_metrics.csv"))
        data["external"][key] = _per_image(paths, positive_from_dice_pos=True)
    return data


def draw_a_subplot(ax, models_df, title, show_ylabel):
    rng = np.random.default_rng(7)
    positions = np.arange(1, len(A_MODELS) + 1)
    for pos, (key, label) in zip(positions, A_MODELS):
        values = models_df[key]["dice"].to_numpy()
        color, fill = A_COLORS[key]
        bp = ax.boxplot(
            values,
            positions=[pos],
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            meanprops=dict(
                marker="D", markerfacecolor="white", markeredgecolor=color,
                markersize=3.2, markeredgewidth=0.8,
            ),
            medianprops=dict(color=color, linewidth=1.3),
            whiskerprops=dict(color=color, linewidth=0.9),
            capprops=dict(color=color, linewidth=0.9),
            boxprops=dict(facecolor=fill, edgecolor=color, linewidth=0.9),
        )
        del bp
        xj = pos + rng.uniform(-0.19, 0.19, size=len(values))
        ax.scatter(
            xj, values, s=7, color=color, alpha=0.62, linewidths=0, zorder=3
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([label for _, label in A_MODELS], rotation=28, ha="right")
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(title, color=INK, pad=4)
    if show_ylabel:
        ax.set_ylabel("Per-image Dice (5-seed mean)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def render_panel_a_on_grid(axes_grid, data_a):
    specs = [
        ("official", True, "Official test — positive (n=24)", "positive"),
        ("external", True, "External — positive (n=32)", "positive"),
        ("official", False, "Official test — negative (n=24)", "negative"),
        ("external", False, "External — negative (n=34)", "negative"),
    ]
    for dataset, is_pos, title, _ in specs:
        col = 0 if dataset == "official" else 1
        row = 0 if is_pos else 1
        ax = axes_grid[row][col]
        sub = {
            k: v[v["positive"] == is_pos]
            for k, v in data_a[dataset].items()
        }
        draw_a_subplot(ax, sub, title, show_ylabel=(col == 0))
        if row == 0 and col == 0:
            ax.text(
                -0.16, 1.10, "(a)", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color=INK, va="bottom",
            )


def make_panel_a(data_a):
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 4.3), gridspec_kw=dict(
            hspace=0.62, wspace=0.28, left=0.085, right=0.985, top=0.9, bottom=0.14
        )
    )
    render_panel_a_on_grid(axes, data_a)
    fig.text(
        0.005, 0.018,
        "Each point = one image (mean over 5 seeds). Negative-image Dice = 1 when the "
        "prediction is empty, 0 otherwise. Box: median and IQR; diamond: mean.",
        fontsize=6.5, color=INK2,
    )
    fig.savefig(FIG_DIR / "fig6_a.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# (b) presence ROC
# ---------------------------------------------------------------------------
def auroc(scores, labels) -> float:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    pos = labels >= 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    while i < scores.size:
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def roc_points(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64) >= 0.5
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    y = labels[order].astype(np.int64)
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tpr = np.r_[0.0, tp[last] / max(y.sum(), 1)]
    fpr = np.r_[0.0, fp[last] / max((1 - y).sum(), 1)]
    return fpr, tpr


def render_panel_b(ax, scores_df):
    grid = np.linspace(0.0, 1.0, 201)
    styles = {
        "internal_test": dict(color=RED, label="Official test"),
        "external": dict(color=BLUE, label="External"),
    }
    summary_glob = {
        "internal_test": "experiments/spc_net/seed_*/eval/test/test_summary.json",
        "external": "experiments/external_eval/spc_net/seed_*/test_summary.json",
    }
    for split in ("internal_test", "external"):
        g = scores_df[scores_df["split"] == split]
        aucs, curves = [], []
        stored_aucs = []
        for p in sorted(ROOT.glob(summary_glob[split])):
            try:
                stored_aucs.append(float(json.load(open(p, encoding="utf-8"))["exist_auroc"]))
            except (KeyError, ValueError, OSError):
                pass
        for seed, gs in g.groupby("seed"):
            fpr, tpr = roc_points(gs["score"].values, gs["label"].values)
            aucs.append(auroc(gs["score"].values, gs["label"].values))
            curves.append(np.interp(grid, fpr, tpr))
        if len(stored_aucs) == len(aucs):
            aucs = np.asarray(stored_aucs)
        else:
            aucs = np.asarray(aucs)
        curves = np.asarray(curves)
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0, ddof=1)
        color = styles[split]["color"]
        ax.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.16, linewidth=0)
        ax.plot(
            grid, mean, color=color, linewidth=1.8,
            label=f"{styles[split]['label']}  AUROC = {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f}",
        )
    ax.plot([0, 1], [0, 1], color="#c9c5be", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Presence branch ROC", color=INK, pad=4)
    ax.legend(loc="lower right", frameon=False, handlelength=1.6,
              borderaxespad=0.2, labelspacing=0.35)
    ax.text(
        -0.19, 1.04, "(b)", transform=ax.transAxes,
        fontsize=10, fontweight="bold", color=INK, va="bottom",
    )


# ---------------------------------------------------------------------------
# (c) Dice_pos vs Dice_neg scatter
# ---------------------------------------------------------------------------
ABL_LABELS = {
    "loss_consistency_only": "Consistency only",
    "loss_no_consistency": "w/o consistency",
    "loss_no_cls_cons": "w/o cls+cons",
    "loss_no_aux": "w/o aux",
    "loss_no_empty_fp": "w/o empty-FP",
    "loss_no_sample_weight": "w/o sample weight",
    "presence_gap": "RCM → GAP",
}
ABL_OFFSETS = {
    "loss_consistency_only": (-6, -2),
    "loss_no_consistency": (6, 2),
    "loss_no_cls_cons": (6, -8),
    "loss_no_aux": (0, -11),
    "presence_gap": (6, -2),
}
# Horizontal alignment for each annotated ablation label.
ABL_HA = {
    "loss_consistency_only": "right",
    "loss_no_consistency": "left",
    "loss_no_cls_cons": "left",
    "loss_no_aux": "center",
    "presence_gap": "left",
}
BASE_LABELS = {
    "attention_unet": "Attention U-Net",
    "convnext_unet": "ConvNeXt-UNet",
    "hiformer": "HiFormer",
    "mseunet": "MSE-U-Net",
    "nnunet": "nnU-Net",
    "plain_unet": "U-Net",
    "resnet152_unet": "ResNet152-UNet",
    "resnet50_unet": "ResNet50-UNet",
    "segformer": "SegFormer",
    "swin_unet": "Swin-UNet",
    "transunet": "TransUNet",
    "unetpp": "UNet++",
}
TRANSFORMER_BASELINES = {"hiformer", "segformer", "swin_unet", "transunet"}


def load_panel_c_data():
    def mean_of(path, key):
        d = json.load(open(path, encoding="utf-8"))[key]
        return float(d["mean"]), float(d["std"])

    main_pos, main_pos_sd = mean_of(ROOT / "experiments/spc_net/all_seeds_summary.json", "dice_pos")
    main_neg, main_neg_sd = mean_of(ROOT / "experiments/spc_net/all_seeds_summary.json", "dice_neg")

    ablations = []
    for p in sorted((ROOT / "experiments/ablations").glob("*/all_seeds_summary.json")):
        name = p.parent.name
        if name == "full":
            continue
        x, xsd = mean_of(p, "dice_pos")
        y, ysd = mean_of(p, "dice_neg")
        ablations.append(dict(name=name, label=ABL_LABELS.get(name, name), x=x, y=y, xsd=xsd, ysd=ysd))

    baselines = []
    for p in sorted((ROOT / "experiments/baselines").glob("*/all_seeds_summary.json")):
        name = p.parent.name
        x, xsd = mean_of(p, "dice_pos")
        y, ysd = mean_of(p, "dice_neg")
        baselines.append(dict(name=name, label=BASE_LABELS.get(name, name), x=x, y=y, xsd=xsd, ysd=ysd))
    return dict(main=dict(x=main_pos, y=main_neg, xsd=main_pos_sd, ysd=main_neg_sd),
                ablations=ablations, baselines=baselines)


def render_panel_c(ax, data_c):
    xlim = (0.45, 0.76)
    ylim = (0.04, 1.08)
    # iso overall Dice lines: overall = (Dice_pos + Dice_neg) / 2 on a 24/24 split
    xs = np.linspace(xlim[0], xlim[1], 200)
    for overall in (0.5, 0.6, 0.7, 0.8):
        ys = 2.0 * overall - xs
        mask = (ys >= ylim[0]) & (ys <= ylim[1])
        if mask.any():
            ax.plot(xs[mask], ys[mask], color="#d9d6d0", linewidth=0.8, zorder=0)
            x_lab = xs[mask][-1] - 0.006
            y_lab = 2.0 * overall - x_lab
            ax.text(
                x_lab, y_lab, f"{overall:.1f}", color="#9a968e", fontsize=7.0,
                ha="right", va="bottom", rotation=-26,
            )

    # baselines: coloured by architecture family
    cnn = [b for b in data_c["baselines"] if b["name"] not in TRANSFORMER_BASELINES]
    trans = [b for b in data_c["baselines"] if b["name"] in TRANSFORMER_BASELINES]
    ax.scatter(
        [b["x"] for b in cnn], [b["y"] for b in cnn],
        s=34, marker="^", color=ORANGE, alpha=0.9,
        edgecolors="white", linewidths=0.7, zorder=2,
        label=f"CNN / U-Net baselines ({len(cnn)})",
    )
    ax.scatter(
        [b["x"] for b in trans], [b["y"] for b in trans],
        s=34, marker="^", color=VIOLET, alpha=0.9,
        edgecolors="white", linewidths=0.7, zorder=2,
        label=f"Transformer baselines ({len(trans)})",
    )
    for b in data_c["baselines"]:
        if b["name"] == "resnet152_unet":
            ax.annotate(
                "ResNet152-UNet", (b["x"], b["y"]), xytext=(-6, 4),
                textcoords="offset points", fontsize=7.0, color=INK2,
                ha="right",
            )
    # ablations
    ax.scatter(
        [a["x"] for a in data_c["ablations"]],
        [a["y"] for a in data_c["ablations"]],
        s=46, marker="o", color=TEAL, edgecolors="white", linewidths=0.9,
        zorder=4, label="Ablations",
    )
    for a in data_c["ablations"]:
        if a["name"] in ABL_OFFSETS:
            dx, dy = ABL_OFFSETS[a["name"]]
            ax.annotate(
                a["label"], (a["x"], a["y"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=6.6, color=INK2,
                ha=ABL_HA[a["name"]],
            )
    # main model
    m = data_c["main"]
    ax.scatter(
        [m["x"]], [m["y"]], s=240, marker="*", color=RED,
        edgecolors="white", linewidths=1.0, zorder=6, label="Ours (main)",
    )
    ax.errorbar(
        [m["x"]], [m["y"]], xerr=[m["xsd"]], yerr=[m["ysd"]],
        fmt="none", ecolor=RED, elinewidth=1.0, capsize=2, zorder=5,
    )
    ax.annotate(
        "Ours", (m["x"], m["y"]), xytext=(0, 12), textcoords="offset points",
        fontsize=8.2, color=RED, fontweight="bold", ha="center",
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Dice on positive images (Dice_pos)")
    ax.set_ylabel("Dice on negative images (Dice_neg)")
    ax.set_title("Positive vs. negative trade-off (official test)", color=INK, pad=4)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False,
        handletextpad=0.35, handlelength=1.3, columnspacing=1.2,
        labelspacing=0.25, borderaxespad=0.0, fontsize=7.6, markerscale=1.0,
    )
    ax.text(
        -0.19, 1.04, "(c)", transform=ax.transAxes,
        fontsize=10, fontweight="bold", color=INK, va="bottom",
    )


# ---------------------------------------------------------------------------
# standalone + combined
# ---------------------------------------------------------------------------
def make_panel_b(scores_df):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.9, bottom=0.14)
    render_panel_b(ax, scores_df)
    fig.savefig(FIG_DIR / "fig6_b.png", dpi=300)
    plt.close(fig)


def make_panel_c(data_c):
    fig, ax = plt.subplots(figsize=(3.7, 3.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.91, bottom=0.27)
    render_panel_c(ax, data_c)
    fig.savefig(FIG_DIR / "fig6_c.png", dpi=300)
    plt.close(fig)


def make_combined(data_a, scores_df, data_c):
    fig = plt.figure(figsize=(7.2, 9.2))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 1.6], hspace=0.62, wspace=0.28,
        left=0.085, right=0.985, top=0.95, bottom=0.135,
    )
    axes_a = [
        [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
    ]
    render_panel_a_on_grid(axes_a, data_a)
    ax_b = fig.add_subplot(gs[2, 0])
    render_panel_b(ax_b, scores_df)
    ax_c = fig.add_subplot(gs[2, 1])
    render_panel_c(ax_c, data_c)
    fig.text(
        0.01, 0.012,
        "(a) Each point = one image (mean over 5 seeds); negative-image Dice = 1 for an empty "
        "prediction, 0 otherwise. (b) Mean ROC ± 1 SD across 5 seeds.\n"
        "(c) Clean single-factor ablations and 12 baselines; light lines mark overall Dice = "
        "0.5/0.6/0.7/0.8 (= [Dice_pos + Dice_neg]/2 on the 24/24 split).",
        fontsize=6.0, color=INK2,
    )
    fig.savefig(FIG_DIR / "fig6_combined.png", dpi=300)
    fig.savefig(FIG_DIR / "fig6_combined.pdf")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data_a = load_panel_a_data()
    scores_csv = DATA_DIR / "presence_scores.csv"
    if not scores_csv.exists():
        raise SystemExit(
            f"{scores_csv} missing - run tools/extract_presence_scores.py first"
        )
    scores_df = pd.read_csv(scores_csv)
    data_c = load_panel_c_data()
    make_panel_a(data_a)
    make_panel_b(scores_df)
    make_panel_c(data_c)
    make_combined(data_a, scores_df, data_c)
    print("saved:", ", ".join(p.name for p in [
        FIG_DIR / "fig6_a.png", FIG_DIR / "fig6_b.png",
        FIG_DIR / "fig6_c.png", FIG_DIR / "fig6_combined.png",
    ]))


if __name__ == "__main__":
    main()
