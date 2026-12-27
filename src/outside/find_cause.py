"""Part 1 of docs/outside_repair/PLAN.md: which image change recovers the outside score?

Uses the pool only. Writes totals to docs/outside_repair/cause/.

Usage (after prepare_vindr_pcxr.py --split train and split_vindr_train.py):
    python src/outside/find_cause.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast, paired_bootstrap
from src.outside.common import (
    RESULTS,
    SEEDS,
    baseline_checkpoint,
    changed_images,
    load_model,
    lung_boxes,
    outside_table,
    score,
)
from src.outside.image_changes import CONDITIONS


def main():
    labels = outside_table("pool")["primary"].to_numpy() > 0.5
    images = changed_images("pool", CONDITIONS)
    scores = {c: np.empty((len(SEEDS), len(labels))) for c in CONDITIONS}
    for row, seed in enumerate(SEEDS):
        model = load_model(baseline_checkpoint(seed))
        for condition in CONDITIONS:
            scores[condition][row] = score(model, images[condition])
        print(f"model seed {seed} scored", flush=True)

    table = pd.DataFrame(
        [
            {"condition": c, "seed": seed, "auroc": auroc_fast(labels, scores[c][row])}
            for c in CONDITIONS
            for row, seed in enumerate(SEEDS)
        ]
    )
    pairs = [(c, "original") for c in CONDITIONS[1:]] + [("lung_framing", "centre_framing")]
    compared = pd.DataFrame(
        [
            {"comparison": f"{a} - {b}", **paired_bootstrap(labels, scores[a], scores[b], 2000, level=99)}
            for a, b in pairs
        ]
    )
    means = table.groupby("condition", sort=False)["auroc"].agg(["mean", "std"])

    out = RESULTS / "cause"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_model.csv", index=False)
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    info = {
        "pneumonia": int(labels.sum()),
        "no_finding": int((~labels).sum()),
        "not_cropped_small_lung_mask": sum(box is None for box in lung_boxes("pool").values()),
        "best_condition": str(means["mean"].idxmax()),
        "interval_percent": 99,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(means.round(4).to_string(), compared.round(4).to_string(index=False), json.dumps(info), sep="\n\n")


if __name__ == "__main__":
    main()
