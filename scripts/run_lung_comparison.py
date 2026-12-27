"""Train the lung-dependence comparison: 4 input variants x 3 seeds, one run at a time.

Finished runs are skipped, so the script can be stopped and started again. A run counts as finished only
after training ends normally; an interrupted run starts again from its first epoch.

Usage:
    python scripts/run_lung_comparison.py --dry-run
    python scripts/run_lung_comparison.py
    python scripts/run_lung_comparison.py --variants baseline fixed_box --seeds 42
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (42, 123, 2024)
BASELINE_CONFIG = "configs/vision_patient_disjoint_dedup_rho_v1_0.yaml"
CONFIGS = {
    "baseline": BASELINE_CONFIG,
    "thorax_only": "configs/vision_lung_thorax_only.yaml",
    "fixed_box": "configs/vision_lung_fixed_box.yaml",
    "random_background": "configs/vision_lung_random_background.yaml",
}
DONE_FILE = "run_complete.json"


def run_name(variant: str, seed: int) -> str:
    """Checkpoint folder name; matches the names that the evaluation scripts look for."""
    if variant == "baseline":
        return "vision_patient_disjoint_dedup_rho_v1_0" if seed == 42 else f"vision_baseline_s{seed}"
    return f"vision_lung_{variant}_s{seed}"


def plan_runs(variants, seeds, checkpoint_root: Path) -> list[dict]:
    """One entry per run, seed by seed, so that an early stop still leaves complete comparisons."""
    runs = []
    for seed in seeds:
        for variant in variants:
            name = run_name(variant, seed)
            folder = checkpoint_root / name
            runs.append(
                {
                    "name": name,
                    "config": CONFIGS[variant],
                    "seed": seed,
                    "checkpoint_dir": folder,
                    "done": (folder / DONE_FILE).is_file(),
                }
            )
    return runs


def main():
    parser = argparse.ArgumentParser(description="Train the lung-dependence comparison.")
    parser.add_argument("--variants", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--log-root", default="logs")
    parser.add_argument("--dry-run", action="store_true", help="List the runs without training.")
    args = parser.parse_args()

    runs = plan_runs(args.variants, args.seeds, Path(args.checkpoint_root))
    for number, run in enumerate(runs, start=1):
        state = "done, skipped" if run["done"] else "to train"
        print(f"[{number}/{len(runs)}] {run['name']}: {state}", flush=True)
        if run["done"] or args.dry_run:
            continue
        command = [
            sys.executable, "src/train.py",
            "--data-config", "configs/data.yaml",
            "--train-config", run["config"],
            "--seed", str(run["seed"]),
            "--checkpoint-dir", str(run["checkpoint_dir"]),
            "--log-dir", str(Path(args.log_root) / run["name"]),
        ]  # fmt: skip
        started = time.time()
        subprocess.run(command, check=True)
        minutes = round((time.time() - started) / 60, 1)
        record = {"config": run["config"], "seed": run["seed"], "minutes": minutes}
        (run["checkpoint_dir"] / DONE_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"    finished in {minutes} minutes", flush=True)


if __name__ == "__main__":
    main()
