"""Aggregate external-validation results into CSV and Markdown.

Reads ``experiments/external_eval/<model>/all_seeds_summary.json`` plus each
seed's ``test_metrics.csv`` (produced by ``test.py --split external``) and
writes a single comparison table.  Overall Dice over all external images is
the primary metric; positive/negative Dice are breakdowns.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "experiments" / "external_eval"

# (run name, display name, group, official-test summary path)
MODELS = [
    ("spc_net", "SPC-Net (ours)", "main", "experiments/spc_net/all_seeds_summary.json"),
    ("plain_unet", "U-Net", "baseline", "experiments/baselines/plain_unet/all_seeds_summary.json"),
    ("attention_unet", "Attention U-Net", "baseline", "experiments/baselines/attention_unet/all_seeds_summary.json"),
    ("unetpp", "UNet++", "baseline", "experiments/baselines/unetpp/all_seeds_summary.json"),
    ("nnunet", "nnU-Net (2D)", "baseline", "experiments/baselines/nnunet/all_seeds_summary.json"),
    ("mseunet", "MSE-U-Net", "baseline", "experiments/baselines/mseunet/all_seeds_summary.json"),
    ("convnext_unet", "ConvNeXt-UNet", "baseline", "experiments/baselines/convnext_unet/all_seeds_summary.json"),
    ("transunet", "TransUNet", "baseline", "experiments/baselines/transunet/all_seeds_summary.json"),
    ("swin_unet", "Swin-UNet", "baseline", "experiments/baselines/swin_unet/all_seeds_summary.json"),
    ("segformer", "SegFormer", "baseline", "experiments/baselines/segformer/all_seeds_summary.json"),
    ("hiformer", "HiFormer", "baseline", "experiments/baselines/hiformer/all_seeds_summary.json"),
    ("resnet50_unet", "ResNet50-UNet", "baseline", "experiments/baselines/resnet50_unet/all_seeds_summary.json"),
    ("resnet152_unet", "ResNet152-UNet", "baseline", "experiments/baselines/resnet152_unet/all_seeds_summary.json"),
    ("vgg16_unet", "VGG16-UNet", "baseline", "experiments/baselines/vgg16_unet/all_seeds_summary.json"),
]

# Optional supplementary variants shown separately (none in the default release).
SUPPLEMENT_MODELS = []

PRIMARY = "dice"
TABLE_COLUMNS = [
    ("dice", "Dice (all)"),
    ("dice_pos", "Dice_pos"),
    ("dice_neg", "Dice_neg"),
    ("hd95", "HD95"),
    ("hd95_pos", "HD95_pos"),
    ("assd", "ASSD"),
    ("cldice", "clDice"),
    ("fp_pixels_sum", "FP px (neg)"),
    ("neg_fp_rate", "负图误检率"),
    ("miss_rate", "阳性漏检率"),
    ("exist_auroc", "AUROC"),
    ("dice_ungated", "Dice (ungated)"),
    ("params_m", "Params(M)"),
    ("gflops", "GFLOPs"),
    ("fps", "FPS"),
]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def seed_summaries(run_dir: Path) -> list[dict]:
    """Per-seed summary JSONs, sorted by seed."""
    out = []
    for folder in sorted(run_dir.glob("seed_*")):
        path = folder / "test_summary.json"
        if path.exists():
            out.append(load_json(path))
    return out


def per_image_rates(run_dir: Path) -> dict:
    """Miss rate on positives and false-positive rate on negatives, per seed.

    Each seed contributes one rate; mean/std are then taken over seeds, matching
    how the other metrics are aggregated.
    """
    miss_rates, neg_fp_rates = [], []
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        if not csv_path.exists():
            continue
        pos, missed, neg_total, neg_fp = 0, 0, 0, 0
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                pos_dice = row.get("dice_pos", "")
                neg_dice = row.get("dice_neg", "")
                fp = float(row.get("fp_pixels", 0) or 0)
                if pos_dice not in ("", "nan") and math.isfinite(float(pos_dice)):
                    pos += 1
                    if float(pos_dice) < 0.05:
                        missed += 1
                elif neg_dice not in ("", "nan") and math.isfinite(float(neg_dice)):
                    neg_total += 1
                    if fp > 0:
                        neg_fp += 1
        if pos:
            miss_rates.append(missed / pos)
        if neg_total:
            neg_fp_rates.append(neg_fp / neg_total)
    return {
        "miss_rate": _mean_std(miss_rates),
        "neg_fp_rate": _mean_std(neg_fp_rates),
    }


def source_split(run_dir: Path) -> dict:
    """Dice split by external source: ids <= 50 (mixed) vs ids > 50 (all-negative)."""
    groups: dict[str, list[float]] = {"le50": [], "gt50": []}
    counts = {"le50": 0, "gt50": 0}
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        if not csv_path.exists():
            continue
        le, gt = [], []
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                dice = float(row["dice"])
                if int(row["id"]) <= 50:
                    le.append(dice)
                else:
                    gt.append(dice)
        if le:
            groups["le50"].append(float(np.mean(le)))
            counts["le50"] = len(le)
        if gt:
            groups["gt50"].append(float(np.mean(gt)))
            counts["gt50"] = len(gt)
    out = {}
    for key in ("le50", "gt50"):
        mean, std = _mean_std(groups[key])
        out[f"{key}_mean"], out[f"{key}_std"] = mean, std
        out[f"{key}_n"] = counts[key]
    return out


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    arr = np.asarray(values, dtype=float)
    return (float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def metric(agg: dict, key: str) -> tuple[float, float]:
    item = agg.get(key)
    if not item:
        return (float("nan"), float("nan"))
    return (float(item["mean"]), float(item.get("std", 0.0)))


def ungated_breakdown(run_dir: Path) -> dict:
    """Ungated Dice overall / positive / negative, averaged over seeds."""
    pos_vals, neg_vals, thresholds = [], [], []
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        summary_path = folder / "test_summary.json"
        if not csv_path.exists():
            continue
        if summary_path.exists():
            summary = load_json(summary_path)
            if "plaque_threshold" in summary:
                thresholds.append(float(summary["plaque_threshold"]))
        pos, neg = [], []
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                value = row.get("dice_ungated", "")
                if value in ("", "nan") or not math.isfinite(float(value)):
                    continue
                value = float(value)
                pos_dice = row.get("dice_pos", "")
                neg_dice = row.get("dice_neg", "")
                if pos_dice not in ("", "nan") and math.isfinite(float(pos_dice)):
                    pos.append(value)
                elif neg_dice not in ("", "nan") and math.isfinite(float(neg_dice)):
                    neg.append(value)
        if pos:
            pos_vals.append(float(np.mean(pos)))
        if neg:
            neg_vals.append(float(np.mean(neg)))
    return {
        "ungated_pos": _mean_std(pos_vals),
        "ungated_neg": _mean_std(neg_vals),
        "threshold": _mean_std(thresholds),
    }


def per_image_means(run_dir: Path, metric: str = "dice") -> dict[str, float]:
    """Seed-averaged per-image metric keyed by image id."""
    values: dict[str, list[float]] = {}
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                value = row.get(metric, "")
                if value in ("", "nan") or not math.isfinite(float(value)):
                    continue
                values.setdefault(row["id"], []).append(float(value))
    return {key: float(np.mean(vals)) for key, vals in values.items()}


def positive_ids(run_dir: Path) -> set[str]:
    ids = set()
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                value = row.get("dice_pos", "")
                if value not in ("", "nan") and math.isfinite(float(value)):
                    ids.add(row["id"])
    return ids


def bootstrap_pair(run_a: str, run_b: str, n_boot: int = 20000, seed: int = 0) -> list[dict]:
    """Paired image-level bootstrap of (model A - model B) Dice."""
    a = per_image_means(EXT_DIR / run_a)
    b = per_image_means(EXT_DIR / run_b)
    pos = positive_ids(EXT_DIR / run_a)
    ids = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
    rng = np.random.default_rng(seed)
    out = []
    for label, subset in (
        ("all", ids),
        ("pos", [i for i in ids if i in pos]),
        ("neg", [i for i in ids if i not in pos]),
    ):
        diff = np.asarray([a[i] - b[i] for i in subset], dtype=float)
        means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
        out.append({
            "subset": label,
            "n": len(diff),
            "mean": float(diff.mean()),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
        })
    return out


def collect(models) -> list[dict]:
    rows: list[dict] = []
    for run_name, display, group, official_path in models:
        run_dir = EXT_DIR / run_name
        agg_path = run_dir / "all_seeds_summary.json"
        if not agg_path.exists():
            rows.append({
                "run": run_name, "model": display, "group": group,
                "n_seeds": 0, "status": "no external results",
            })
            continue
        agg = load_json(agg_path)
        seeds = seed_summaries(run_dir)
        rates = per_image_rates(run_dir)
        split = source_split(run_dir)
        row = {
            "run": run_name,
            "model": display,
            "group": group,
            "n_seeds": len(seeds),
            "status": "ok",
            **split,
        }
        for key, _ in TABLE_COLUMNS:
            if key in ("miss_rate", "neg_fp_rate"):
                row[f"{key}_mean"], row[f"{key}_std"] = rates[key]
            else:
                row[f"{key}_mean"], row[f"{key}_std"] = metric(agg, key)

        official = load_json(ROOT / official_path) if (ROOT / official_path).exists() else {}
        row["official_dice_mean"], row["official_dice_std"] = metric(official, "dice")
        row["gap_mean"] = row["dice_mean"] - row["official_dice_mean"]
        row["per_seed_dice"] = [float(s.get("dice", float("nan"))) for s in seeds]
        if group == "supplement":
            extra = ungated_breakdown(run_dir)
            row["ungated_pos_mean"], row["ungated_pos_std"] = extra["ungated_pos"]
            row["ungated_neg_mean"], row["ungated_neg_std"] = extra["ungated_neg"]
            row["threshold_mean"], row["threshold_std"] = extra["threshold"]
        rows.append(row)
    return rows


def fmt(mean: float, std: float, digits: int = 3) -> str:
    if mean is None or not math.isfinite(mean):
        return "—"
    if std is None or not math.isfinite(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def write_csv(rows: list[dict]) -> Path:
    path = EXT_DIR / "summary.csv"
    fields = ["group", "model", "run", "n_seeds", "status"]
    for key, _ in TABLE_COLUMNS:
        fields += [f"{key}_mean", f"{key}_std"]
    fields += ["official_dice_mean", "official_dice_std", "gap_mean"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return path


def _finite(value) -> bool:
    return value not in ("", "nan", None) and math.isfinite(float(value))


def dataset_stats() -> dict:
    """Composition and per-subset counts from the main model's seed 42 metrics."""
    csv_path = EXT_DIR / "spc_net" / "seed_42" / "test_metrics.csv"
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8", newline="")))
    pos_ids = {r["id"] for r in rows if _finite(r.get("dice_pos"))}
    neg_ids = {r["id"] for r in rows if _finite(r.get("dice_neg"))}
    mixed = [r["id"] for r in rows if int(r["id"]) <= 50]
    gt50 = [r["id"] for r in rows if int(r["id"]) > 50]
    mixed_pos = [i for i in mixed if i in pos_ids]
    mixed_neg = [i for i in mixed if i in neg_ids]
    gt50_pos = [i for i in gt50 if i in pos_ids]
    return {
        "n_total": len(rows),
        "n_pos": len(pos_ids),
        "n_neg": len(neg_ids),
        "mixed_n": len(mixed),
        "mixed_pos": len(mixed_pos),
        "mixed_neg": len(mixed_neg),
        "gt50_n": len(gt50),
        "gt50_pos": len(gt50_pos),
        "gt50_neg": len(gt50) - len(gt50_pos),
    }


def worst_positives(run_names: list[str], top_k: int = 10) -> tuple[list[dict], list[dict]]:
    """Rank positives by cross-model, seed-averaged Dice."""
    pos_ids = positive_ids(EXT_DIR / "spc_net")
    per_model = {run: per_image_means(EXT_DIR / run) for run in run_names}
    scored = []
    for uid in sorted(pos_ids, key=lambda x: int(x) if x.isdigit() else x):
        vals = [per_model[run][uid] for run in run_names if uid in per_model[run]]
        if vals:
            scored.append({"id": uid, "dice": float(np.mean(vals)), "n_models": len(vals)})
    scored.sort(key=lambda x: x["dice"])
    return scored[:top_k], scored


def subset_stats(run_name: str, exclude: set[str] | None = None, mixed_only: bool = False) -> dict:
    """Per-seed mean±std of overall/positive/negative Dice on a subset."""
    exclude = exclude or set()
    run_dir = EXT_DIR / run_name
    buckets: dict[str, list[float]] = {"overall": [], "pos": [], "neg": []}
    for folder in sorted(run_dir.glob("seed_*")):
        csv_path = folder / "test_metrics.csv"
        if not csv_path.exists():
            continue
        rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8", newline="")))
        rows = [r for r in rows if r["id"] not in exclude]
        if mixed_only:
            rows = [r for r in rows if int(r["id"]) <= 50]
        allv = [float(r["dice"]) for r in rows]
        posv = [float(r["dice"]) for r in rows if _finite(r.get("dice_pos"))]
        negv = [float(r["dice"]) for r in rows if _finite(r.get("dice_neg"))]
        if allv:
            buckets["overall"].append(float(np.mean(allv)))
        if posv:
            buckets["pos"].append(float(np.mean(posv)))
        if negv:
            buckets["neg"].append(float(np.mean(negv)))
    return {key: _mean_std(vals) for key, vals in buckets.items()}


def write_markdown(rows: list[dict], supplement: list[dict]) -> Path:
    ok = [r for r in rows if r["status"] == "ok"]
    missing = [r for r in rows if r["status"] != "ok"]
    ok.sort(key=lambda r: r["dice_mean"], reverse=True)
    stats = dataset_stats()
    n_total, n_pos, n_neg = stats["n_total"], stats["n_pos"], stats["n_neg"]
    le_n, gt_n = stats["mixed_n"], stats["gt50_n"]
    empty_ref = n_neg / n_total if n_total else float("nan")

    main_row = next(r for r in ok if r["group"] == "main")
    baselines = [r for r in ok if r["group"] == "baseline"]
    runner = baselines[0] if baselines else main_row
    official = load_json(ROOT / "experiments/spc_net/all_seeds_summary.json")
    official_pos = metric(official, "dice_pos")

    lines = [
        "# 外部验证结果汇总",
        "",
        f"> 数据：`data/external`，{n_total} 张（{n_pos} 阳性 / {n_neg} 阴性，均有人工标注）：",
        f"> 1–50 中的 {le_n} 张混合图（{stats['mixed_pos']} 阳性 + {stats['mixed_neg']} 阴性）",
        f"> + 51–87 的 {gt_n} 张图（{stats['gt50_pos']} 阳性 + {stats['gt50_neg']} 阴性）。",
        "> 评估：`test.py --split external --plaque-threshold 0`，letterbox 到 512×512；",
        "> 每个模型 5 个 seed（42–46）的 `best.pth`，表中为 mean±std。",
        "> **主排序 = 全部图像的整体 Dice**；`Dice_pos` / `Dice_neg` 为阳性/阴性分解。",
        "> `FP px (neg)` 为 512 网格上阴性图的假阳性像素总和；`负图误检率` = 有任意假阳性的阴性图比例；",
        "> `阳性漏检率` = 阳性图 Dice_pos < 0.05 的比例。HD95/ASSD 单位为 512 网格像素。",
        "> `官方测试 Dice` 为同一 checkpoint 在 Ar-PlaqSegm1 官方 test（作验证集）上的结果，仅用于观察域偏移。",
        "",
        "## 1. 外部验证总表（按整体 Dice 降序）",
        "",
        "| 组 | 模型 | n | **Dice (all)** | Dice_pos | Dice_neg | HD95 | HD95_pos | ASSD | clDice | FP px (neg) | 负图误检率 | 阳性漏检率 | AUROC | 官方测试 Dice | 域差 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in ok:
        cells = [
            "主模型" if row["group"] == "main" else "基线",
            row["model"],
            str(row["n_seeds"]),
            f"**{fmt(row['dice_mean'], row['dice_std'])}**",
            fmt(row["dice_pos_mean"], row["dice_pos_std"]),
            fmt(row["dice_neg_mean"], row["dice_neg_std"]),
            fmt(row["hd95_mean"], row["hd95_std"], 1),
            fmt(row["hd95_pos_mean"], row["hd95_pos_std"], 1),
            fmt(row["assd_mean"], row["assd_std"], 1),
            fmt(row["cldice_mean"], row["cldice_std"]),
            fmt(row["fp_pixels_sum_mean"], row["fp_pixels_sum_std"], 1),
            fmt(row["neg_fp_rate_mean"], row["neg_fp_rate_std"]),
            fmt(row["miss_rate_mean"], row["miss_rate_std"]),
            fmt(row["exist_auroc_mean"], row["exist_auroc_std"]),
            fmt(row["official_dice_mean"], row["official_dice_std"]),
            f"{row['gap_mean']:+.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        f"| 参考 | 全部输出空掩码 | — | {empty_ref:.3f} | 0.000 | 1.000 | — | — | — | — | 0 | 0.000 | 1.000 | — | — | — |",
        "",
        f"> 空-空 Dice 按项目约定记为 1，因此“全部输出空掩码”在 {n_pos} 阳性 / {n_neg} 阴性上是 "
        f"{n_neg}/{n_total} = {empty_ref:.3f}。",
        "> 该参考行说明：外部集上整体 Dice 必须结合 Dice_pos、漏检率一起看，单看整体 Dice 会被阴性图抬高。",
    ]

    if missing:
        lines.append("")
        for row in missing:
            lines.append(f"> {row['model']}：无可用 checkpoint（{row['status']}），未纳入汇总。")

    mixed_by_run = {r["run"]: subset_stats(r["run"], mixed_only=True) for r in ok}
    lines += [
        "",
        "## 2. 外部集按来源拆分（重要）",
        "",
        f"> 1–50 中的 **{le_n} 张混合图**（{stats['mixed_pos']} 阳性 + {stats['mixed_neg']} 阴性，小写 `.jpg`），",
        f"> 以及 51–87 的 **{gt_n} 张图**（{stats['gt50_pos']} 阳性 + {stats['gt50_neg']} 阴性，大写 `.JPG`）。",
        "> 两批的编号段与扩展名不同；全阴子集会让“输出空图”的模型自动获得很高 Dice。",
        "",
        f"| 模型 | 混合整体 (n={le_n}) | 混合阳性 | 混合阴性 | 51–87 Dice (n={gt_n}) | 全 {n_total} 张 Dice |",
        "|---|---|---|---|---|---|",
    ]
    for row in ok:
        ms = mixed_by_run[row["run"]]
        lines.append(
            f"| {row['model']} | {fmt(*ms['overall'])} | {fmt(*ms['pos'])} | {fmt(*ms['neg'])} | "
            f"{fmt(row['gt50_mean'], row['gt50_std'])} | {fmt(row['dice_mean'], row['dice_std'])} |"
        )
    main_ms = mixed_by_run[main_row["run"]]
    runner_ms = mixed_by_run[runner["run"]]
    lines += [
        "",
        f"> 主模型混合子集整体 {fmt(*main_ms['overall'])}（阳性 {fmt(*main_ms['pos'])}，阴性 {fmt(*main_ms['neg'])}），"
        f"{runner['model']} 为 {fmt(*runner_ms['overall'])}（阳性 {fmt(*runner_ms['pos'])}，阴性 {fmt(*runner_ms['neg'])}）；",
        f"> 51–87 子集主模型 {fmt(main_row['gt50_mean'], main_row['gt50_std'])}，"
        f"{runner['model']} 为 {fmt(runner['gt50_mean'], runner['gt50_std'])}。",
        "> 若 51–87 是另一来源的“正常/阴性对照”批次，建议分开报告，避免整体 Dice 被全阴图抬高。",
    ]

    supp = [r for r in supplement if r["status"] == "ok"]
    if supp:
        s = supp[0]
        lines += [
            "",
            "## 3. 补充：硬门控变体（阈值在官方验证集上校准）",
            "",
            "> 该 checkpoint 属于 RCM+CCM+硬门控配置；presence 阈值由 `calibrate.py` 在官方 test 上选定，",
            f"> 未在外部数据上重新校准（平均阈值 {fmt(s.get('threshold_mean', float('nan')), s.get('threshold_std', float('nan')), 2)}）。",
            f"> 外部集上按官方阈值门控：整体 Dice {fmt(s['dice_mean'], s['dice_std'])}，",
            f"> 与该配置自身的无门控 {fmt(s['dice_ungated_mean'], s['dice_ungated_std'])} 基本持平"
            f"（门控 pos {fmt(s['dice_pos_mean'], s['dice_pos_std'])} vs 无门控 {fmt(s['ungated_pos_mean'], s['ungated_pos_std'])}；",
            f"> 门控 neg {fmt(s['dice_neg_mean'], s['dice_neg_std'])} vs 无门控 {fmt(s['ungated_neg_mean'], s['ungated_neg_std'])}），",
            f"> 但仍低于主模型 {fmt(main_row['dice_mean'], main_row['dice_std'])}。",
            "",
            "| 模型 | n | 阈值 | 门控 Dice | 无门控 Dice | 门控 Dice_pos | 无门控 Dice_pos | 门控 Dice_neg | 无门控 Dice_neg |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in supp:
            cells = [
                row["model"], str(row["n_seeds"]),
                fmt(row["threshold_mean"], row["threshold_std"], 2),
                f"**{fmt(row['dice_mean'], row['dice_std'])}**",
                fmt(row["dice_ungated_mean"], row["dice_ungated_std"]),
                fmt(row["dice_pos_mean"], row["dice_pos_std"]),
                fmt(row["ungated_pos_mean"], row["ungated_pos_std"]),
                fmt(row["dice_neg_mean"], row["dice_neg_std"]),
                fmt(row["ungated_neg_mean"], row["ungated_neg_std"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. 每个 seed 的整体 Dice",
        "",
        "| 模型 | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 |",
        "|---|---|---|---|---|---|",
    ]
    for row in ok:
        vals = [f"{v:.3f}" if math.isfinite(v) else "—" for v in row["per_seed_dice"]]
        lines.append(f"| {row['model']} | " + " | ".join(vals) + " |")

    run_names = [r["run"] for r in ok]
    worst, _ = worst_positives(run_names, top_k=10)
    worst_ids = {item["id"] for item in worst}
    lines += [
        "",
        "## 5. 最差阳性图（跨模型平均 Dice 最低的 10 张）",
        "",
        "> 先把每个模型 5 个 seed 的逐图 Dice 取平均，再对全部模型取平均。",
        "",
        "| id | 所属子集 | 跨模型平均 Dice |",
        "|---|---|---|",
    ]
    for item in worst:
        subset = "1–50 混合" if int(item["id"]) <= 50 else "51–87"
        lines.append(f"| {item['id']} | {subset} | {item['dice']:.3f} |")

    lines += [
        "",
        "去掉这 10 张后（仍按现有图像数计算）：",
        "",
        "| 模型 | 子集 | 全部 | 去掉最差 10 张 |",
        "|---|---|---|---|",
    ]
    for row in (main_row, runner):
        for subset_name, mixed_only in (("全部", False), ("混合 1–50", True)):
            base = subset_stats(row["run"], mixed_only=mixed_only)
            excl = subset_stats(row["run"], exclude=worst_ids, mixed_only=mixed_only)
            lines.append(
                f"| {row['model']} | {subset_name} | {fmt(*base['overall'])} | {fmt(*excl['overall'])} |"
            )

    boot = bootstrap_pair("spc_net", runner["run"])
    lines += [
        "",
        "## 6. 主模型 vs 最强基线：逐图配对 bootstrap",
        "",
        "> 对每个模型先把 5 个 seed 的逐图 Dice 取平均，再按图像配对作 20,000 次 bootstrap；",
        f"> 差值为 SPC-Net − {runner['model']}。CI 不跨 0 才说明差异稳定。",
        "",
        "| 子集 | n | 平均差 | 95% CI | 解读 |",
        "|---|---|---|---|---|",
    ]
    for item in boot:
        if item["lo"] > 0:
            reading = "主模型更高（显著）"
        elif item["hi"] < 0:
            reading = "主模型更低（显著）"
        else:
            reading = "差异不显著"
        label = {"all": "全部", "pos": "阳性", "neg": "阴性"}[item["subset"]]
        lines.append(
            f"| {label} | {item['n']} | {item['mean']:+.3f} | "
            f"[{item['lo']:+.3f}, {item['hi']:+.3f}] | {reading} |"
        )

    below_empty = sum(1 for r in baselines if r["dice_mean"] < empty_ref)
    diff_all = main_row["dice_mean"] - runner["dice_mean"]
    lines += [
        "",
        "## 7. 说明与注意事项",
        "",
        f"- **域偏移仍存在但已缓解。** 主模型官方 test 整体 Dice {fmt(main_row['official_dice_mean'], main_row['official_dice_std'])}"
        f" → 外部 {fmt(main_row['dice_mean'], main_row['dice_std'])}；"
        f"阳性 Dice {fmt(*official_pos)} → {fmt(main_row['dice_pos_mean'], main_row['dice_pos_std'])}；",
        f"  阳性漏检率 {fmt(main_row['miss_rate_mean'], main_row['miss_rate_std'])}；"
        f"较旧 70 张版本（主模型整体 0.588、阳性 0.375）{'明显改善' if main_row['dice_mean'] > 0.588 else '未改善'}",
        "  （注意新旧样本集不同：66 张 vs 70 张、阳性 32 vs 34，不是严格配对比较）。",
        f"- **整体排名：** 主模型 {fmt(main_row['dice_mean'], main_row['dice_std'])}，"
        f"最强基线 {runner['model']} {fmt(runner['dice_mean'], runner['dice_std'])}，"
        f"差值 {diff_all:+.3f}（逐图配对 bootstrap 见第 6 节）。",
        f"  主模型阳性 Dice {fmt(main_row['dice_pos_mean'], main_row['dice_pos_std'])}，"
        f"基线最高为 {fmt(max(row['dice_pos_mean'] for row in baselines), max(row['dice_pos_std'] for row in baselines))}；"
        f"阴性 Dice 主模型 {fmt(main_row['dice_neg_mean'], main_row['dice_neg_std'])}。",
        f"- **混合子集的阴性误检是主模型的最弱项。** 1–50 的 {stats['mixed_neg']} 张阴性图主模型 Dice 只有 "
        f"{fmt(*main_ms['neg'])}，{runner['model']} 为 {fmt(*runner_ms['neg'])}；主模型总阴性 Dice "
        f"{fmt(main_row['dice_neg_mean'], main_row['dice_neg_std'])} 主要靠 51–87 的 {stats['gt50_neg']} 张干净全阴图"
        f"（{fmt(main_row['gt50_mean'], main_row['gt50_std'])}）拉高。若外部部署场景是带 UI 的混合图，这个误检需要单独处理。",
        f"- **空-空 Dice 约定会抬高整体 Dice。** 按项目约定，空预测 vs 空标注记 Dice=1，",
        f"  “全部输出空掩码”在 {n_pos} 阳性 / {n_neg} 阴性上就有 {n_neg}/{n_total}={empty_ref:.3f}；",
        f"  {len(baselines)} 个可评测 baseline 中 {below_empty} 个低于该值；"
        f"主模型比全空高 {main_row['dice_mean'] - empty_ref:+.3f}。",
        "- 外部结果必须同时看 Dice_pos、阳性漏检率和阴性误检率，不能只看整体 Dice。",
        f"- **presence 分支：** 主模型外部 AUROC "
        f"{fmt(main_row['exist_auroc_mean'], main_row['exist_auroc_std'])}。"
        + (f"硬门控变体外部整体 Dice {fmt(supp[0]['dice_mean'], supp[0]['dice_std'])}。" if supp else ""),
        "- **选模口径不同。** 主模型 `best.pth` 按整体 Dice 选模；baseline 按 `dice_pos` 选模",
        "  （见各自 config）。这会让 baseline 的阳性指标略有优势、阴性指标吃亏，比较时需注意。",
        "- 官方 test 同时承担验证与模型选择，其 Dice 偏乐观；外部集没有参与任何训练或选模。",
        "- 所有 baseline 均按原训练配置（仅 Dice+BCE、无 presence/RCM/CCM/门控）直接用 `best.pth` 评测。",
        "- VGG16-UNet 只有 seed 42 的训练启动日志、没有 `best.pth`，因此未纳入；如需补齐需重新训练。",
        "- 外部数据为 `.jpg`/`.JPG`；`datasets/plaque_dataset.py` 的外部发现逻辑已扩展为同时识别",
        "  png/jpg/jpeg（官方 png 路径不受影响），因此可直接用 `--split external --data-root data/external`。",
        "",
    ]
    path = ROOT / "RESULTS_EXTERNAL.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect(MODELS)
    supplement = collect(SUPPLEMENT_MODELS)
    csv_path = write_csv(rows)
    md_path = write_markdown(rows, supplement)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    for group, items in (("main/baselines", rows), ("supplement", supplement)):
        print(f"\n[{group}]")
        ok = [r for r in items if r["status"] == "ok"]
        ok.sort(key=lambda r: r["dice_mean"], reverse=True)
        for row in ok:
            print(f"{row['model']:28s} dice={fmt(row['dice_mean'], row['dice_std'])} "
                  f"pos={fmt(row['dice_pos_mean'], row['dice_pos_std'])} "
                  f"neg={fmt(row['dice_neg_mean'], row['dice_neg_std'])}")


if __name__ == "__main__":
    main()
