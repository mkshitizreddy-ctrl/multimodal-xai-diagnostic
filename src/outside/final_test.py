"""The single final test of docs/outside_repair/PLAN.md, on the hold-out and the official test split.

Refuses to run unless parts 1 and 2 are complete, and refuses to run twice.

Usage:
    python src/outside/final_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast, paired_bootstrap
from src.outside.common import (
    BUDGETS,
    RESULTS,
    SEEDS,
    STARTS,
    baseline_checkpoint,
    changed_images,
    load_model,
    outside_table,
    repaired_checkpoint,
    score,
)


def sensitivity_at(labels: np.ndarray, scores: np.ndarray, specificity: float = 0.9) -> float:
    """Share of pneumonia found when `specificity` of the comparison images are called normal."""
    threshold = np.quantile(scores[~labels], specificity, method="higher")
    return float((scores[labels] > threshold).mean())


def main():
    out = RESULTS / "final"
    cause = RESULTS / "cause" / "run_info.json"
    models = {
        (start, budget): [repaired_checkpoint(start, budget, run) for run in range(runs)]
        for budget, runs in BUDGETS.items()
        for start in STARTS
    }
    if (out / "per_model.csv").exists():
        raise SystemExit("The final test has already been run. The plan allows it only once.")
    missing = [str(p) for paths in models.values() for p in paths if not p.exists()]
    if missing or not cause.exists():
        raise SystemExit(f"Parts 1 and 2 are not finished ({len(missing)} models missing).")
    best = json.loads(cause.read_text(encoding="utf-8"))["best_condition"]

    rows, comparisons = [], []
    for split in ("holdout", "test"):
        labels = outside_table(split)["primary"].to_numpy() > 0.5
        images = changed_images(split, list(dict.fromkeys(["original", best])))
        scores = {}
        originals = [load_model(baseline_checkpoint(seed)) for seed in SEEDS]
        for condition, pictures in images.items():
            scores["guangzhou", "0", condition] = [score(model, pictures) for model in originals]
        for (start, budget), paths in models.items():
            print(f"{split}: {start} start, {budget} images", flush=True)
            scores[start, budget, "original"] = [score(load_model(p), images["original"]) for p in paths]
        for (start, budget, condition), values in scores.items():
            rows += [
                {"split": split, "start": start, "local_images": budget, "condition": condition, "run": run,
                 "auroc": auroc_fast(labels, v), "sensitivity_at_90_specificity": sensitivity_at(labels, v),
                 "pneumonia": int(labels.sum()), "no_finding": int((~labels).sum())}
                for run, v in enumerate(values)
            ]  # fmt: skip
        pairs = [
            (f"guangzhou - imagenet, {b} images", ("guangzhou", b, "original"), ("imagenet", b, "original"))
            for b in BUDGETS
        ]
        if best != "original":
            unchanged = ("guangzhou", "0", "original")
            pairs.append((f"{best} - original, no retraining", ("guangzhou", "0", best), unchanged))
        for name, first, second in pairs:
            result = paired_bootstrap(labels, np.stack(scores[first]), np.stack(scores[second]), 2000)
            comparisons.append({"split": split, "comparison": name, **result})

    out.mkdir(parents=True, exist_ok=True)
    table, compared = pd.DataFrame(rows), pd.DataFrame(comparisons).round(4)
    table.to_csv(out / "per_model.csv", index=False)
    compared.to_csv(out / "comparisons.csv", index=False)
    measures = ["auroc", "sensitivity_at_90_specificity"]
    summary = table.groupby(["split", "start", "local_images", "condition"], sort=False)[measures]
    summary = summary.agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    print(summary.to_string(), compared.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
