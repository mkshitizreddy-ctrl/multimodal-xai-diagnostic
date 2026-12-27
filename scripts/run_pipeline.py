"""Run the whole lung-dependence experiment: data, checks, lung masks and training.

Every step that is already finished is skipped, so the script can be closed and started again.

Usage:
    python scripts/run_pipeline.py
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = "data/processed_patient_disjoint_dedup_rho_v1_0"
AUDIT = "docs/dataset_audit/audit_summary.json"

# (title, script, file that exists once the step is finished; None = always run)
STEPS = [
    (
        "Download the X-rays and prepare them",
        "data/scripts/prepare_pneumonia_dataset.py",
        "data/processed/test.csv",
    ),
    (
        "Remove duplicates and split by patient",
        "data/scripts/prepare_patient_disjoint_dedup_dataset.py",
        "data/processed_patient_disjoint_dedup_v1/split_report.csv",
    ),
    (
        "Build the final split files",
        "data/scripts/make_patient_disjoint_dedup_rho_variants.py",
        f"{SPLIT}/test.csv",
    ),
    ("Check labels, patients and duplicates", "data/scripts/audit_dataset.py", AUDIT),
    ("Find the lungs in every X-ray", "src/explain/cache_split_masks.py", "data/lung_masks/test.npz"),
    ("Train the 12 models", "scripts/run_lung_comparison.py", None),
]


def audit_problems(summary: dict) -> list[str]:
    """Reasons not to train; possible leaks are reported by the audit but do not stop the run."""
    problems = []
    if summary["label_mismatches"]:
        problems.append(f"{summary['label_mismatches']} labels disagree with the source file names")
    if summary["exact_duplicate_images"]:
        problems.append(f"{summary['exact_duplicate_images']} duplicate images remain")
    if summary["pneumonia_patients"]["keys_in_several_splits"]:
        problems.append("a Pneumonia patient appears in more than one split")
    if summary["test_split_matches_published_results"] is not True:
        problems.append("the test split differs from the published one")
    return problems


def main():
    os.chdir(ROOT)
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}
    for number, (title, script, output) in enumerate(STEPS, start=1):
        print(f"\n{'=' * 70}\nSTEP {number} of {len(STEPS)}: {title}\n{'=' * 70}", flush=True)
        if output and Path(output).is_file():
            print("Already done, skipped.", flush=True)
        else:
            started = time.time()
            subprocess.run([sys.executable, script], check=True, env=environment)
            print(f"Step finished in {(time.time() - started) / 60:.1f} minutes.", flush=True)
        if output == AUDIT:
            problems = audit_problems(json.loads(Path(AUDIT).read_text(encoding="utf-8")))
            if problems:
                raise SystemExit("Stopped before training: " + "; ".join(problems))
    print("\nALL DONE. The 12 models are in the checkpoints folder.")


if __name__ == "__main__":
    main()
