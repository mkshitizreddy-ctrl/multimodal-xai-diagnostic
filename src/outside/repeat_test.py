"""Does the gain of the chest X-ray start repeat on other images? Rules: docs/outside_repair/PLAN_7_REPEAT.md.

Scores the 54 models of few_labels_test.py on the hold-out and the official test split. Trains nothing.
Results are computed once and saved as totals only.

Usage:
    python src/outside/repeat_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import RESULTS, SMALL_RUNS, changed_images, load_model, outside_table, score
from src.outside.few_labels_test import OLD_STARTS, SIZES, checkpoint

SPLITS = ("holdout", "test")
MODELS_USED = [(start, size) for start in ("chest", *OLD_STARTS) for size in SIZES]
SMALL_EFFECT, RUNS_NEEDED, TOLERANCE = 0.02, 8, 0.002


def average_gain(groups, level: float, samples: int = 2000, seed: int = 0) -> dict:
    """AUROC gain averaged over image groups (labels, new, old), with scores as [runs, images].

    Draws images within group and class, and the runs, which are the same models in every group.
    """
    rng = np.random.default_rng(seed)
    classes = [(np.flatnonzero(labels), np.flatnonzero(~labels)) for labels, _new, _old in groups]

    def gains(indexes):
        return np.array(
            [
                [auroc_fast(y[i], n[i]) - auroc_fast(y[i], o[i]) for n, o in zip(new, old)]
                for (y, new, old), i in zip(groups, indexes)
            ]
        )

    observed = gains([np.arange(len(labels)) for labels, _new, _old in groups])
    per_run, draws = observed.mean(0), []
    for _ in range(samples):
        drawn = gains([np.concatenate([rng.choice(c, len(c)) for c in pair]) for pair in classes])
        draws.append(rng.choice(drawn.mean(0), len(per_run)).mean())
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return {
        "value": float(per_run.mean()), "ci_low": float(low), "ci_high": float(high),
        "min_run": float(per_run.min()), "max_run": float(per_run.max()),
        "runs_improved": int((per_run > 0).sum()), "lowest_group": float(observed.mean(1).min()),
        "interval_percent": level,
    }  # fmt: skip


def verdict(result: dict) -> str:
    """The table of the plan."""
    small = result["ci_high"] < SMALL_EFFECT
    if result["ci_low"] > 0 and result["runs_improved"] >= RUNS_NEEDED and result["lowest_group"] > 0:
        return "repeated, but small" if small else "repeated"
    return "not repeated" if small else "unclear"


def check_old_scores(table: pd.DataFrame, saved: pd.DataFrame) -> None:
    """Stops if the old models do not score as in the final test."""
    keys = ["split", "start", "local_images", "run"]
    saved = saved[saved["condition"] == "original"].astype({"local_images": str})
    both = table[table["start"].isin(OLD_STARTS)].merge(saved, on=keys, suffixes=("", "_saved"))
    if len(both) != len(SPLITS) * len(OLD_STARTS) * len(SIZES) * SMALL_RUNS:
        raise SystemExit("The saved scores of the final test are incomplete. No result was saved.")
    if (both["auroc"] - both["auroc_saved"]).abs().max() > TOLERANCE:
        raise SystemExit("The old models do not score as in the final test. No result was saved.")


def analyse(labels: dict, scores: dict, samples: int = 2000):
    """Every comparison of the plan; `scores[split][start, size]` is [runs, images]."""
    rows = []
    for old in OLD_STARTS:
        for size in SIZES:
            groups = {s: (labels[s], scores[s]["chest", size], scores[s][old, size]) for s in SPLITS}
            main_one = old == "guangzhou" and size == "100"
            for name, chosen in (("both", list(groups.values())), *((s, [groups[s]]) for s in SPLITS)):
                is_main = main_one and name == "both"
                rows.append(
                    {"comparison": f"chest - {old}", "local_images": size, "images": name,
                     "role": "main" if is_main else "extra",
                     **average_gain(chosen, 95 if is_main else 99, samples)}
                )  # fmt: skip
    return pd.DataFrame(rows), verdict(next(row for row in rows if row["role"] == "main"))


def main():
    out, saved = RESULTS / "repeat", RESULTS / "final" / "per_model.csv"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The repeat test has already been run. Its results are computed only once.")
    paths = {key: [checkpoint(*key, run) for run in range(SMALL_RUNS)] for key in MODELS_USED}
    if not all(path.exists() for group in paths.values() for path in group) or not saved.exists():
        raise SystemExit("Some models or the scores of the final test are missing. Nothing was scored.")

    labels, scores, rows = {}, {}, []
    for split in SPLITS:
        print(f"Preparing and scoring: {split}", flush=True)
        labels[split] = outside_table(split)["primary"].to_numpy() > 0.5
        images = changed_images(split, ["original"])["original"]
        scores[split] = {
            key: np.stack([score(load_model(p), images) for p in group]) for key, group in paths.items()
        }
        rows += [
            {"split": split, "start": start, "local_images": size, "run": run,
             "auroc": auroc_fast(labels[split], values)}
            for (start, size), group in scores[split].items() for run, values in enumerate(group)
        ]  # fmt: skip
    table = pd.DataFrame(rows)
    check_old_scores(table, pd.read_csv(saved))
    print("The old models score as before. Computing the intervals", flush=True)
    compared, answer = analyse(labels, scores)

    totals = table.groupby(["split", "start", "local_images"], sort=False)["auroc"]
    totals = totals.agg(["mean", "std", "min", "max"]).add_prefix("auroc_").reset_index()
    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "totals.csv", index=False)
    (out / "verdict.json").write_text(json.dumps({"main": answer}, indent=2) + "\n", encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    print(f"\nVERDICT BY THE WRITTEN RULE: {answer}")


if __name__ == "__main__":
    main()
