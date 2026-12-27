"""Statistics for the outside-hospital test (numpy only)."""

import numpy as np
from scipy.stats import rankdata


def auroc_fast(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC from ranks, ties counted as one half."""
    labels = np.asarray(labels, dtype=bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        raise ValueError("AUROC needs both classes")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def sens_spec(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    """Sensitivity and specificity when scores >= threshold are called pneumonia."""
    labels = np.asarray(labels, dtype=bool)
    called = np.asarray(scores) >= threshold
    return float(called[labels].mean()), float((~called[~labels]).mean())


def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Observed score with the largest sensitivity + specificity (lowest one when tied)."""
    candidates = np.unique(scores)
    totals = [sum(sens_spec(labels, scores, c)) for c in candidates]
    return float(candidates[int(np.argmax(totals))])


def paired_bootstrap(
    labels: np.ndarray, first: np.ndarray, second: np.ndarray, samples: int, seed: int = 0, level: float = 95
) -> dict[str, float]:
    """Seed-averaged AUROC difference (first - second) with a `level`% interval over images.

    `first` and `second` are [seeds, images]. Images are resampled within each class and the same
    resample is used for every model. The interval does not include training-seed variation, so the
    smallest and largest single-seed differences are returned with it.
    """
    labels = np.asarray(labels, dtype=bool)

    def differences(index):
        y = labels[index]
        return [auroc_fast(y, a[index]) - auroc_fast(y, b[index]) for a, b in zip(first, second)]

    observed = differences(np.arange(len(labels)))
    positives, negatives = np.flatnonzero(labels), np.flatnonzero(~labels)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        resampled = [rng.choice(group, len(group)) for group in (positives, negatives)]
        draws.append(np.mean(differences(np.concatenate(resampled))))
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return {
        "difference": float(np.mean(observed)), "ci_low": float(low), "ci_high": float(high),
        "min_seed": float(min(observed)), "max_seed": float(max(observed)),
    }  # fmt: skip
