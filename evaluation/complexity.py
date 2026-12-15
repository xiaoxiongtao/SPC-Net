"""Model complexity metrics: parameters, FLOPs, FPS and latency.

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode`` and are
therefore approximate (convolution / matmul / linear dominated ops).  FPS is
measured with batch size 1, after warm-up, on the selected device.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 1, 512, 512),
    device: str | torch.device = "cpu",
) -> int | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        device = torch.device(device)
        was_training = model.training
        model.eval()
        x = torch.randn(*input_size, device=device)
        counter = FlopCounterMode(display=False)
        with torch.no_grad():
            with counter:
                model(x)
        if was_training:
            model.train()
        return int(counter.get_total_flops())
    except Exception:
        return None


def measure_fps(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 1, 512, 512),
    device: str | torch.device = "cpu",
    warmup: int = 5,
    runs: int | None = None,
) -> tuple[float, float]:
    """Return ``(fps, latency_ms_per_image)`` for batch size 1."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    x = torch.randn(*input_size, device=device)

    if runs is None:
        runs = 30 if device.type == "cuda" else 10

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    if was_training:
        model.train()

    fps = float(runs / max(elapsed, 1e-9))
    latency_ms = float(elapsed / max(runs, 1) * 1000.0)
    return fps, latency_ms


def model_stats(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 1, 512, 512),
    device: str | torch.device = "cpu",
    warmup: int = 5,
    runs: int | None = None,
) -> dict:
    device = torch.device(device)
    params = count_parameters(model, trainable_only=False)
    trainable = count_parameters(model, trainable_only=True)
    flops = count_flops(model, input_size=input_size, device=device)
    fps, latency_ms = measure_fps(
        model,
        input_size=input_size,
        device=device,
        warmup=warmup,
        runs=runs,
    )
    return {
        "params": params,
        "params_m": params / 1e6,
        "trainable_params": trainable,
        "trainable_params_m": trainable / 1e6,
        "flops": flops,
        "gflops": (flops / 1e9) if flops is not None else None,
        "fps": fps,
        "latency_ms": latency_ms,
        "input_size": list(input_size),
        "device": str(device),
        "flops_note": "approximate (conv/matmul via FlopCounterMode)",
    }
