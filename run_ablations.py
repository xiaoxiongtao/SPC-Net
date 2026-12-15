"""Run the single-factor ablation suite around ``configs/spc_net.yaml``.

Each config changes exactly one factor relative to ``full.yaml``.  All runs use
the main model's protocol: 512x512, 5 seeds, ``monitor: dice`` (overall Dice),
early-stopping patience 20.

Examples
--------
    python run_ablations.py --group core --list
    python run_ablations.py --group core --seeds 42,43,44 --test
    python run_ablations.py --group all --seeds 42,43,44,45,46 --test
    python run_ablations.py --only full,loss_no_consistency --seeds 42
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs" / "ablations"

CORE = [
    "full",
    "loss_no_consistency",
    "loss_consistency_only",
    "loss_no_cls_cons",
    "loss_no_aux",
    "loss_no_empty_fp",
    "loss_no_sample_weight",
    "presence_gap",
]
OPTIONAL = [
    "presence_cadp",
    "presence_rcm_hr",
    "train_no_pretrain",
    "train_256",
    "data_positive_only",
    "loss_no_dice",
    "loss_no_bce",
]

GROUPS = {
    "core": CORE,
    "loss": [
        "full",
        "loss_no_consistency",
        "loss_consistency_only",
        "loss_no_cls_cons",
        "loss_no_aux",
        "loss_no_empty_fp",
        "loss_no_sample_weight",
        "loss_no_dice",
        "loss_no_bce",
    ],
    "presence": ["full", "presence_gap", "presence_cadp", "presence_rcm_hr"],
    "training": ["full", "train_no_pretrain", "train_256", "data_positive_only"],
    "optional": OPTIONAL,
    "all": CORE + OPTIONAL,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V2 plaque ablations")
    parser.add_argument("--group", default="core", choices=sorted(GROUPS))
    parser.add_argument("--only", default=None, help="Comma-separated config names")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds, e.g. 42,43,44")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="1 epoch, 2 batches per split")
    parser.add_argument("--test", action="store_true", help="Run test.py after each config")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip a config if every selected seed already has best.pth")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true", help="List selected configs and exit")
    return parser.parse_args()


def selected_names(args: argparse.Namespace) -> list[str]:
    if args.only:
        names = [name.strip() for name in args.only.split(",") if name.strip()]
    else:
        names = list(GROUPS[args.group])
    return list(dict.fromkeys(names))


def config_path(name: str) -> Path:
    return CONFIG_DIR / f"{name}.yaml"


def done_seeds(output_dir: Path, seeds: list[int]) -> bool:
    return all((output_dir / f"seed_{seed}" / "best.pth").exists() for seed in seeds)


def main() -> None:
    args = parse_args()
    names = selected_names(args)

    missing = [name for name in names if not config_path(name).exists()]
    if missing:
        raise SystemExit(f"Missing configs: {missing}")

    if args.list:
        print(f"group={args.group} ({len(names)} configs)")
        for name in names:
            cfg = yaml.safe_load(config_path(name).read_text(encoding="utf-8"))
            print(f"  {name:26s} seeds={cfg.get('seeds')}  output={cfg.get('output_dir')}")
        return

    print(f"group={args.group} | configs={len(names)} | seeds={args.seeds or 'from config'}")
    ran: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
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
        if args.seeds:
            command += ["--seeds", args.seeds]
        else:
            command += ["--all-seeds"]
        if args.device:
            command += ["--device", args.device]
        if args.epochs is not None:
            command += ["--epochs", str(args.epochs)]
        if args.num_workers is not None:
            command += ["--num-workers", str(args.num_workers)]
        if args.smoke:
            command += ["--smoke", "--output-dir", f"experiments/ablations/_smoke/{name}"]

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
                f"experiments/ablations/_smoke/{name}"
                if args.smoke
                else str(cfg["output_dir"])
            )
            test_command = [sys.executable, "test.py", "--run-dir", run_dir, "--all-seeds"]
            if args.num_workers is not None:
                test_command += ["--num-workers", str(args.num_workers)]
            if args.device:
                test_command += ["--device", str(args.device)]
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
