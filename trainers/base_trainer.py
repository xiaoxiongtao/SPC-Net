"""Training and validation loop for carotid plaque segmentation."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation import aggregate_metrics, compute_metrics, presence_metrics
from utils.postprocess import plaque_gate


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        objective: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        device: torch.device,
        config: dict,
        save_dir: str | Path,
        model_stats: dict | None = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.objective = objective
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model_stats = model_stats or {}

        training_cfg = config.get("training", {})
        self.epochs = int(training_cfg.get("epochs", 100))
        amp_setting = str(training_cfg.get("amp_dtype", "fp16")).lower()
        self.amp = (
            bool(training_cfg.get("amp", True))
            and device.type == "cuda"
            and amp_setting != "off"
        )
        if self.amp and amp_setting == "bf16" and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16
        # bf16 has enough range and does not need gradient scaling.
        self.use_scaler = self.amp and self.amp_dtype == torch.float16
        self.grad_clip = training_cfg.get("grad_clip", 1.0)
        self.patience = int(training_cfg.get("early_stopping_patience", 0) or 0)
        self.nan_patience_steps = int(training_cfg.get("nan_patience_steps", 0) or 0)
        self.limit_train_batches = training_cfg.get("limit_train_batches")
        self.limit_val_batches = training_cfg.get("limit_val_batches")
        self.monitor = training_cfg.get("monitor", "dice")
        self.mode = training_cfg.get("mode", "max")
        self.pixel_spacing_mm = config.get("data", {}).get("pixel_spacing_mm")
        self.plaque_threshold = float(
            (config.get("plaque", {}) or {}).get("exist_threshold", 0.5)
        )

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        self.history: list[dict] = []
        self.best_metric: float | None = None
        self.best_epoch: int | None = None
        self.epochs_no_improve = 0
        self._nan_streak = 0
        self._zero_val_streak = 0
        self._abort = False

        self.logger = self._build_logger()

    # ------------------------------------------------------------------
    def _build_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"plaque.{self.save_dir}.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
        )
        fh = logging.FileHandler(self.save_dir / "train.log", mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    # ------------------------------------------------------------------
    def _to_device(self, batch: dict) -> dict:
        return {
            key: value.to(self.device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
        }

    @staticmethod
    def _as_dict(outputs) -> dict:
        return outputs if isinstance(outputs, dict) else {"mask": outputs}

    def _batch_dice_iou(self, logits, target) -> tuple[float, float]:
        with torch.no_grad():
            pred = (torch.sigmoid(logits) > 0.5).float()
            dims = (1, 2, 3)
            inter = (pred * target).sum(dims)
            denom = pred.sum(dims) + target.sum(dims)
            dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
            union = ((pred + target) > 0).sum(dims)
            iou = (inter + 1e-6) / (union + 1e-6)
        return float(dice.mean().item()), float(iou.mean().item())

    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        totals: dict[str, float] = {}
        n_seen = 0

        total_train = len(self.train_loader)
        if self.limit_train_batches:
            total_train = min(total_train, int(self.limit_train_batches))
        pbar = tqdm(
            self.train_loader,
            total=total_train,
            desc=f"Epoch {epoch + 1}/{self.epochs} [train]",
            leave=False,
            dynamic_ncols=True,
        )
        for step, batch in enumerate(pbar):
            if self.limit_train_batches and step >= int(self.limit_train_batches):
                break
            batch = self._to_device(batch)
            image = batch["image"]

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp,
            ):
                outputs = self.model(image)
                parts = self.objective(outputs, batch)
                loss = parts["loss"]

            if not torch.isfinite(loss):
                self._nan_streak += 1
                self.logger.warning(
                    "Non-finite loss at epoch %d step %d (streak %d), skipping",
                    epoch + 1,
                    step,
                    self._nan_streak,
                )
                if (
                    self.nan_patience_steps
                    and self._nan_streak >= self.nan_patience_steps
                ):
                    self.logger.error(
                        "Too many consecutive non-finite losses; restoring best "
                        "checkpoint and stopping this run."
                    )
                    self._restore_best()
                    self._abort = True
                    break
                continue
            self._nan_streak = 0

            if self.use_scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        float(self.grad_clip),
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        float(self.grad_clip),
                    )
                self.optimizer.step()

            batch_size = image.size(0)
            n_seen += batch_size
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * batch_size

            dice, _ = self._batch_dice_iou(
                self._as_dict(outputs)["mask"].detach(), batch["mask"]
            )
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{dice:.4f}",
                lr=f"{self.optimizer.param_groups[0]['lr']:.2e}",
            )

        denom = max(n_seen, 1)
        return {key: value / denom for key, value in totals.items()}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        rows: list[dict] = []
        scores: list[float] = []
        labels: list[float] = []
        loss_total, loss_count = 0.0, 0

        total = len(self.val_loader)
        if self.limit_val_batches:
            total = min(total, int(self.limit_val_batches))
        pbar = tqdm(
            self.val_loader,
            total=total,
            desc="[val]",
            leave=False,
            dynamic_ncols=True,
        )
        for step, batch in enumerate(pbar):
            if self.limit_val_batches and step >= int(self.limit_val_batches):
                break
            batch = self._to_device(batch)
            image = batch["image"]

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp,
            ):
                outputs = self.model(image)
                loss = self.objective(outputs, batch)["loss"]

            batch_size = image.size(0)
            if torch.isfinite(loss):
                loss_total += float(loss) * batch_size
                loss_count += batch_size

            out = self._as_dict(outputs)
            probs = torch.sigmoid(out["mask"].float())
            ungated = None
            if out.get("exist") is not None:
                exist = torch.sigmoid(out["exist"].float())
                gated = plaque_gate(probs, exist, self.plaque_threshold, mode="hard")
                pred = (gated > 0.5).cpu().numpy()
                ungated = (probs > 0.5).cpu().numpy()
                scores.extend(exist.cpu().tolist())
                labels.extend(batch["presence"].cpu().tolist())
            else:
                pred = (probs > 0.5).cpu().numpy()
            gt = batch["mask"].cpu().numpy()
            metas = batch.get("meta", [None] * batch_size)

            for k in range(batch_size):
                meta = metas[k] or {}
                row = compute_metrics(
                    pred[k, 0],
                    gt[k, 0],
                    pixel_spacing_mm=self.pixel_spacing_mm,
                )
                row["id"] = meta.get("id", "")
                if ungated is not None:
                    ung = compute_metrics(
                        ungated[k, 0],
                        gt[k, 0],
                        pixel_spacing_mm=self.pixel_spacing_mm,
                    )
                    row["dice_ungated"] = ung["dice"]
                    row["hd95_ungated"] = ung["hd95"]
                rows.append(row)

        metrics = aggregate_metrics(rows)
        if scores:
            metrics.update(presence_metrics(scores, labels))
        # Checkpoint-selection metric that is 0 for a trivial all-empty model
        # (dice_pos=0, dice_neg=1) and penalizes false positives on negatives.
        # Using overall dice instead rewards predicting nothing on 50/50 data.
        dp, dn = metrics.get("dice_pos"), metrics.get("dice_neg")
        if dp is not None and dn is not None and np.isfinite(dp) and np.isfinite(dn):
            metrics["balanced_dice"] = float(dp + dn - 1.0)
        metrics["loss"] = loss_total / max(loss_count, 1)
        return metrics

    # ------------------------------------------------------------------
    def _restore_best(self) -> None:
        best_path = self.save_dir / "best.pth"
        if not best_path.exists():
            return
        state = torch.load(best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.logger.warning(
            "Restored best checkpoint from epoch %s", state.get("epoch")
        )

    def _is_better(self, value: float | None) -> bool:
        if value is None or not np.isfinite(value):
            return False
        if self.best_metric is None:
            return True
        return value > self.best_metric if self.mode == "max" else value < self.best_metric

    def _save_checkpoint(self, path: Path, epoch: int, metric: float | None) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict()
                if self.scheduler is not None
                else None,
                "best_metric": self.best_metric,
                "config": self.config,
                "model_stats": self.model_stats,
            },
            path,
        )

    def _save_history(self) -> None:
        if not self.history:
            return
        fieldnames = sorted({key for row in self.history for key in row})
        with open(self.save_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def _save_summary(self) -> None:
        summary = {
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "monitor": self.monitor,
            "mode": self.mode,
            "epochs_completed": len(self.history),
            "model_stats": self.model_stats,
            "config": self.config,
        }
        with open(self.save_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # ------------------------------------------------------------------
    def train(self) -> dict:
        self.logger.info(
            "Start training: epochs=%d device=%s amp=%s dtype=%s",
            self.epochs,
            self.device,
            self.amp,
            self.amp_dtype if self.amp else "off",
        )
        if self.model_stats:
            self.logger.info(
                "Model: params=%.3fM GFLOPs=%s FPS=%.1f",
                self.model_stats.get("params_m", float("nan")),
                (
                    f"{self.model_stats['gflops']:.2f}"
                    if self.model_stats.get("gflops") is not None
                    else "n/a"
                ),
                self.model_stats.get("fps", float("nan")),
            )

        start = time.time()
        epoch_bar = tqdm(
            range(1, self.epochs + 1), desc="train", unit="epoch", dynamic_ncols=True
        )
        for epoch in epoch_bar:
            t0 = time.time()
            train_metrics = self.train_epoch(epoch - 1)
            val_metrics = self.validate()
            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            row = {
                "epoch": epoch,
                "lr": lr,
                "time_sec": time.time() - t0,
                **{f"train/{key}": value for key, value in train_metrics.items()},
                **{f"val/{key}": value for key, value in val_metrics.items()},
            }
            self.history.append(row)
            self._save_history()

            monitor_value = val_metrics.get(self.monitor)
            improved = self._is_better(monitor_value)

            # Detect a numerical collapse (e.g. AMP overflow) that survived the
            # per-step NaN guard: the metric falls from a healthy value to ~0.
            if (
                self.best_metric is not None
                and self.best_metric > 0.5
                and monitor_value is not None
                and monitor_value <= 1e-8
            ):
                self._zero_val_streak += 1
            else:
                self._zero_val_streak = 0

            self.logger.info(
                "Epoch %03d | train_loss=%.4f | val_loss=%.4f val_dice=%.4f "
                "val_hd95=%.2f val_cldice=%.4f | %s=%.4f",
                epoch,
                train_metrics.get("loss", float("nan")),
                val_metrics.get("loss", float("nan")),
                val_metrics.get("dice", float("nan")),
                val_metrics.get("hd95", float("nan")),
                val_metrics.get("cldice", float("nan")),
                self.monitor,
                monitor_value if monitor_value is not None else float("nan"),
            )

            if improved:
                self.best_metric = float(monitor_value)
                self.best_epoch = epoch
                self.epochs_no_improve = 0
                self._save_checkpoint(self.save_dir / "best.pth", epoch, monitor_value)
                self.logger.info("  new best %s=%.4f -> best.pth", self.monitor, monitor_value)
            else:
                self.epochs_no_improve += 1

            self._save_checkpoint(self.save_dir / "last.pth", epoch, monitor_value)
            epoch_bar.set_postfix(
                best=f"{self.best_metric:.4f}" if self.best_metric is not None else "nan",
                dice=f"{val_metrics.get('dice', float('nan')):.4f}",
            )

            if self.patience and self.epochs_no_improve >= self.patience:
                self.logger.info(
                    "Early stopping at epoch %d (no improvement for %d epochs)",
                    epoch,
                    self.patience,
                )
                break

            if self._abort:
                self.logger.error(
                    "Stopping run at epoch %d after numerical instability", epoch
                )
                break
            if self._zero_val_streak >= 2:
                self.logger.error(
                    "Validation metric collapsed to 0 for 2 epochs; restoring "
                    "best checkpoint and stopping."
                )
                self._restore_best()
                break

        self._save_summary()
        self.logger.info(
            "Training finished in %.1f s | best %s=%.4f at epoch %s",
            time.time() - start,
            self.monitor,
            self.best_metric if self.best_metric is not None else float("nan"),
            self.best_epoch,
        )
        return {
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "history": self.history,
        }
