"""Run the plain segmentation baseline suite.

All baselines use the same data, 512x512 input, Dice+BCE loss, no presence
head and no gate; only the network changes.

Examples
--------
python run_baselines.py --list
python run_baselines.py --seeds 42,43,44 --skip-existing
python run_baselines.py --only plain_unet,swin_unet --seeds 42
python run_baselines.py --all-seeds --skip-existing --test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs" / "baselines"

BASELINES = [
    "plain_unet",
    "attention_unet",
    "unetpp",
    "nnunet",
    "mseunet",
    "convnext_unet",
    "transunet",
    "swin_unet",
    "segformer",
    "hiformer",
    "vgg16_unet",
    "resnet50_unet",
    "resnet152_unet",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run plaque segmentation baselines")
    parser.add_argument("--only", default=None, help="Comma-separated config names")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds")
    parser.add_argument("--all-seeds", action="store_true",
                        help="Use the seeds list in each config (default if --seeds is omitted)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--test", action="store_true", help="Run test.py after each config")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args()


def config_path(name: str) -> Path:
    return CONFIG_DIR / f"{name}.yaml"


def done_seeds(output_dir: Path, seeds: list[int]) -> bool:
    return all((output_dir / f"seed_{seed}" / "best.pth").exists() for seed in seeds)


def main() -> None:
    args = parse_args()
    names = (
        [name.strip() for name in args.only.split(",") if name.strip()]
        if args.only
        else list(BASELINES)
    )
    names = list(dict.fromkeys(names))
    missing = [name for name in names if not config_path(name).exists()]
    if missing:
        raise SystemExit(f"Missing configs: {missing}")

    if args.list:
        print(f"{len(names)} baselines")
        for name in names:
            cfg = yaml.safe_load(config_path(name).read_text(encoding="utf-8"))
            print(
                f"  {name:18s} model={cfg['model']['name']:16s} "
                f"batch={cfg['data'].get('batch_size')} seeds={cfg.get('seeds')}"
            )
        return

    print(f"configs={len(names)} | seeds={args.seeds or 'from config'}")
    ran, skipped, failed = [], [], []
    start = time.time()

    for index, name in enumerate(names, 1):
        path = config_path(name)
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        output_dir = ROOT / str(cfg.get("output_dir", ""))
        seeds = (
            [int(s) for s in args.seeds.split(",") if s.strip()]
            if args.seeds
            else [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
        )
        if args.skip_existing and done_seeds(output_dir, seeds):
            print(f"[{index}/{len(names)}] skip {name} (all seeds done)")
            skipped.append(name)
            continue

        command = [sys.executable, "train.py", "--config", str(path.relative_to(ROOT))]
        command += ["--seeds", args.seeds] if args.seeds else ["--all-seeds"]
        if args.device:
            command += ["--device", args.device]
        if args.epochs is not None:
            command += ["--epochs", str(args.epochs)]
        if args.batch_size is not None:
            command += ["--batch-size", str(args.batch_size)]
        if args.lr is not None:
            command += ["--lr", str(args.lr)]
        if args.num_workers is not None:
            command += ["--num-workers", str(args.num_workers)]
        if args.smoke:
            command += ["--smoke", "--output-dir", f"experiments/baselines/_smoke/{name}"]

        print(f"\n[{index}/{len(names)}] {name}")
        print("  " + " ".join(command))
        if args.dry_run:
            continue

        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            print(f"  FAILED: {name} (exit {result.returncode})")
            failed.append(name)
            if args.stop_on_error:
                break
            continue
        ran.append(name)

        if args.test:
            run_dir = (
                f"experiments/baselines/_smoke/{name}"
                if args.smoke
                else str(cfg["output_dir"])
            )
            test_command = [sys.executable, "test.py", "--run-dir", run_dir, "--all-seeds"]
            if args.num_workers is not None:
                test_command += ["--num-workers", str(args.num_workers)]
            if args.device:
                test_command += ["--device", args.device]
            print("  " + " ".join(test_command))
            test_result = subprocess.run(test_command, cwd=ROOT)
            if test_result.returncode != 0:
                print(f"  TEST FAILED: {name} (exit {test_result.returncode})")
                failed.append(f"{name}:test")

    elapsed = (time.time() - start) / 60.0
    print(f"\nDone in {elapsed:.1f} min | ran={len(ran)} skipped={len(skipped)} failed={len(failed)}")
    if failed:
        print("failed:", ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
