# SPC-Net

Official PyTorch implementation of

> **Segmentation–Presence Consistency Learning for Carotid Ultrasound Atherosclerotic Plaque Segmentation**

SPC-Net (**S**egmentation–**P**resence **C**onsistency **Net**work) is a multi-task framework for atherosclerotic plaque segmentation in carotid B-mode ultrasound images. It jointly predicts a pixel-wise plaque mask and an image-level plaque-presence label, and enforces consistency between the two branches during training. No presence-based gating is applied at inference.

<p align="center">
  <img src="framework1.jpg" alt="SPC-Net framework" width="100%">
</p>

<p align="center">
  <img src="framework2.jpg" alt="SPC-Net architecture details" width="100%">
</p>

## Method Overview

- **Encoder**: ImageNet-pretrained ConvNeXt-Tiny adapted to single-channel grayscale input.
- **Decoder**: four-stage convolutional U-Net decoder producing segmentation outputs at strides 4/8/16/32. The three coarser outputs act as auxiliary heads for deep supervision.
- **Presence branch**: region-confidence fusion aggregates the four segmentation outputs into region weights and combines them with the coarsest encoder feature map to predict image-level plaque presence. The pooling stage is followed by a lightweight binary classifier.
- **Joint objective** (`losses/objectives.py`):
  - weighted Dice + BCE segmentation loss with positive/negative image weights,
  - empty-mask false-positive penalty for plaque-free images,
  - deep supervision on the auxiliary heads,
  - binary cross-entropy for image-level presence,
  - segmentation–presence consistency loss: a symmetric MSE between the presence-head probability and a differentiable mask-evidence score `q` derived from the main segmentation output.

The region-confidence aggregation is inspired by the RCM idea of Gan et al. (IEEE JBHI 2025); the backbone, decoder, binary plaque task, consistency objective and training protocol are specific to this work.

## Repository Structure

```text
SPC-Net/
├── configs/
│   ├── spc_net.yaml             # main SPC-Net configuration
│   ├── ablations/               # single-factor ablation configurations
│   └── baselines/               # plain segmentation baseline configurations
├── datasets/
│   ├── plaque_dataset.py        # Ar-PlaqSegm1 / external dataset loader
│   └── transforms.py            # letterbox resize, augmentation, collation
├── evaluation/                  # Dice, IoU, HD95, ASSD, clDice, presence, complexity
├── losses/                      # Dice/BCE losses and SPCObjective
├── models/
│   ├── spc_net.py               # SPC-Net (SPCNet)
│   ├── common.py / decoder.py   # shared building blocks
│   ├── convnext_unet.py / unet.py
│   └── baseline/                # comparison networks (13 baselines)
├── trainers/                    # training and validation loop
├── tools/                       # visualization, dataset statistics, external summary, figures
├── notebooks/                   # single-image inference + LayerCAM demo notebook
├── utils/                       # config, runtime, post-processing helpers
├── train.py                     # training entry point
├── test.py                      # evaluation / external validation entry point
├── run_ablations.py             # batch runner for ablation configurations
├── run_baselines.py             # batch runner for baseline configurations
├── framework1.jpg / framework2.jpg
├── requirements.txt
└── .gitignore
```

## Installation

Python >= 3.10 is recommended. Install a CUDA-matched `torch` / `torchvision` first, then the remaining requirements:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data Preparation

The main experiments use **Ar-PlaqSegm1**:

- Rulloni et al., *An open B-mode ultrasound database for deep learning-based atherosclerotic plaque segmentation*, Scientific Data, 2026. DOI: [10.1038/s41597-026-06952-7](https://doi.org/10.1038/s41597-026-06952-7)

Default layout:

```text
data/Ar-PlaqSegm1/
├── train/<id>.png, <id>_labeled.png   # 493 pairs
└── test/<id>.png,  <id>_labeled.png   # 48 pairs
```

Images are 800×800 and are aspect-preserving letterboxed to 512×512 by default. `presence` labels are derived from the masks (empty mask = plaque-free). The official `test/` folder is used as the validation set during training, following the protocol of this work; for an unbiased check use an external dataset with `--split external`.

External data can follow the same `test/` layout or be a flat directory of `<id>.png` / `<id>_labeled.png` (or `.jpg`) pairs:

```text
data/external/
├── 001.jpg
├── 001_labeled.png
└── ...
```

If external annotations are stored as polygons in JSON files, `tools/json_to_mask.py` can rasterise them into `*_labeled.png` masks.

## Training

Main model configuration: [`configs/spc_net.yaml`](configs/spc_net.yaml)

```bash
# Single seed
python train.py --config configs/spc_net.yaml --seed 42

# All seeds listed in the config (default: 42-46)
python train.py --config configs/spc_net.yaml --all-seeds

# Selected seeds
python train.py --config configs/spc_net.yaml --seeds 42,43,44

# Smoke test (1 epoch, 2 batches per split)
python train.py --config configs/spc_net.yaml --seed 42 --smoke

# Custom dataset location
python train.py --config configs/spc_net.yaml --seed 42 --data-root /path/to/Ar-PlaqSegm1
```

Checkpoints and logs are written to:

```text
experiments/spc_net/seed_42/
├── best.pth        # best validation checkpoint
├── last.pth
├── history.csv
├── config.yaml
├── model_stats.json
└── train.log
```

## Evaluation

```bash
# Single checkpoint
python test.py --checkpoint experiments/spc_net/seed_42/best.pth

# All seeds + mean/std summary
python test.py --run-dir experiments/spc_net --all-seeds --plaque-threshold 0

# Save predicted masks
python test.py --checkpoint experiments/spc_net/seed_42/best.pth --save-masks
```

Results are written next to the checkpoint under `eval/<split>/`:

```text
test_metrics.csv     # per-image metrics
test_summary.json    # aggregate metrics
model_stats.json     # parameters, FLOPs, FPS, latency
predictions/         # saved masks (with --save-masks)
```

Reported metrics include overall Dice, Dice on plaque-positive / plaque-negative images, IoU, HD95, ASSD, clDice, false-positive pixels, and presence AUROC / F1. Following the evaluation protocol of this work, the primary metric is whole-dataset Dice, with positive/negative Dice as breakdowns.

### External Validation

```bash
python test.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --split external \
    --data-root /path/to/external \
    --plaque-threshold 0
```

Set `data.pixel_spacing_mm` in the config if pixel spacing is known to additionally report area error in mm².

## Ablations

Single-factor ablation configurations are in [`configs/ablations/`](configs/ablations/). Each config changes exactly one factor relative to `full.yaml` (the main SPC-Net model).

```bash
# List configurations
python run_ablations.py --group core --list

# Core ablations, 5 seeds, train + test
python run_ablations.py --group core --seeds 42,43,44,45,46 --test

# Optional ablations
python run_ablations.py --group optional --seeds 42,43,44,45,46 --test

# Specific configurations
python run_ablations.py --only full,loss_no_consistency --seeds 42 --num-workers 0
```

Ablation groups:

| Group | Configurations |
|---|---|
| `core` | `full`, `loss_no_consistency`, `loss_consistency_only`, `loss_no_cls_cons`, `loss_no_aux`, `loss_no_empty_fp`, `loss_no_sample_weight`, `presence_gap` |
| `optional` | `presence_cadp`, `presence_rcm_hr`, `train_no_pretrain`, `train_256`, `data_positive_only`, `loss_no_dice`, `loss_no_bce` |

Outputs are written to `experiments/ablations/<config>/`.

## Baselines

Thirteen plain segmentation baselines are included under `models/baseline/` and trained with the same data protocol (Dice + BCE, no presence head, no consistency loss): U-Net, Attention U-Net, UNet++, nnU-Net (2D), MSE-U-Net, ConvNeXt-UNet, VGG16-UNet, ResNet50-UNet, ResNet152-UNet, TransUNet, Swin-UNet, SegFormer, and HiFormer.

```bash
# List baselines
python run_baselines.py --list

# Train + test selected seeds
python run_baselines.py --seeds 42,43,44 --skip-existing --test

# All baselines, all seeds
python run_baselines.py --all-seeds --skip-existing --test
```

Outputs are written to `experiments/baselines/<baseline>/`.

## Visualization

```bash
# Prediction montage (image / GT / prediction / overlay / gated)
python tools/visualize_predictions.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --output tools/vis/spc_net_results.png

# LayerCAM heatmaps for the segmentation output
python tools/visualize_heatmaps.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --target mask \
    --output tools/vis/spc_net_layercam.png

# LayerCAM heatmaps for the presence branch
python tools/visualize_heatmaps.py \
    --checkpoint experiments/spc_net/seed_42/best.pth \
    --target exist \
    --output tools/vis/spc_net_presence.png
```

For an interactive single-image demo (segmentation, per-image metrics and encoder/decoder LayerCAM), open [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Analysis and Figures

The scripts below reproduce the paper's dataset statistics and comparison figures from the evaluation outputs. Run `test.py` first so that each seed has `eval/test/test_metrics.csv` and `eval/test/test_summary.json` (and external results are placed under `experiments/external_eval/<model>/seed_<s>/`).

```bash
# Dataset composition, plaque-area and plaque-count statistics
python tools/plot_dataset_stats.py

# Export per-image presence probabilities for the main model (5 seeds)
python tools/extract_presence_scores.py

# Per-image Dice distributions, presence ROC and positive/negative trade-off
python tools/plot_fig6.py

# Aggregate external-validation results into a Markdown/CSV comparison table
python tools/summarize_external.py
```

Generated figures are written to `visualizations/figures/`.

## Acknowledgement

- Dataset: Rulloni et al., *An open B-mode ultrasound database for deep learning-based atherosclerotic plaque segmentation*, Scientific Data, 2026.
- The region-confidence aggregation in the presence branch is adapted from the RCM concept in: Gan et al., *A Region and Category Confidence-Based Multi-Task Network for Carotid Ultrasound Image Segmentation and Classification*, IEEE JBHI, 2025.

## Citation

If you find this code useful, please cite:

```bibtex
@article{spcnet2027,
  title   = {Segmentation-Presence Consistency Learning for Carotid Ultrasound Atherosclerotic Plaque Segmentation},
  author  = {Xiongtao Xiao},
  journal = {},
  year    = {2027}
}
```
