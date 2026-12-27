"""Divide the prepared VinDr-PCXR training split into a pool and a hold-out (docs/outside_repair/PLAN.md).

Run prepare_vindr_pcxr.py for both splits first. Everything stays under data/external/ (gitignored).

Usage:
    python data/scripts/split_vindr_train.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.scripts.audit_dataset import difference_hash, near_duplicate_pairs


def choose_holdout(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Boolean vector with `fraction` of each class, drawn at random."""
    rng = np.random.default_rng(seed)
    chosen = np.zeros(len(labels), dtype=bool)
    for value in np.unique(labels):
        members = np.flatnonzero(labels == value)
        chosen[rng.choice(members, round(len(members) * fraction), replace=False)] = True
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Split the VinDr-PCXR training images.")
    parser.add_argument("--external-dir", type=Path, default=Path("data/external/vindr-pcxr-prepared"))
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-distance", type=int, default=8)
    args = parser.parse_args()

    targets = {name: args.external_dir / f"{name}.csv" for name in ("holdout", "pool")}
    if any(path.exists() for path in targets.values()):
        print("The split already exists and is not changed.")
        return

    def load(split):
        table = pd.read_csv(args.external_dir / f"{split}.csv").dropna(subset=["primary"])
        hashes = []
        for name in table["Image Index"]:
            with Image.open(args.external_dir / "images" / name) as image:
                hashes.append(difference_hash(image))
        return table.reset_index(drop=True), np.stack(hashes)

    table, hashes = load("train")
    _official, official_hashes = load("test")
    holdout = choose_holdout(table["primary"].to_numpy(), args.holdout_fraction, args.seed)
    pool = np.flatnonzero(~holdout)
    kept_apart = np.concatenate([hashes[holdout], official_hashes])
    pairs = near_duplicate_pairs(hashes[pool], kept_apart, args.max_distance)
    pool = np.setdiff1d(pool, pool[sorted({i for i, _j, _distance in pairs})])

    for name, part in (("holdout", table[holdout]), ("pool", table.iloc[pool])):
        part.to_csv(targets[name], index=False)
        positives = int(part["primary"].sum())
        print(f"{name}: {positives} pneumonia, {len(part) - positives} no finding")
    print(f"{int((~holdout).sum()) - len(pool)} look-alike images removed from the pool")


if __name__ == "__main__":
    main()
