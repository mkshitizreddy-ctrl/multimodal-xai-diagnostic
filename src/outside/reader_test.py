"""Do label differences between radiologists explain part of the drop?

Rules: docs/outside_repair/PLAN_2_LABELS.md.

Uses the pool, trains nothing, saves totals only and refuses to run a second time.

Usage:
    python src/outside/reader_test.py
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.explain.external_eval_utils import auroc_fast
from src.outside.common import (
    EXTERNAL,
    RESULTS,
    SEEDS,
    SIZE,
    baseline_checkpoint,
    changed_images,
    load_model,
    outside_table,
    score,
)
from src.outside.image_changes import change

SOURCE = Path("data/external/vindr-pcxr/vindr-pcxr-1.0.0")
MAIN, SECOND = "framing_and_brightness", "original"
DENSE = ("Consolidation", "Diffuse aveolar opacity")  # the dataset's own spelling
FREQUENT = ("D", "E")  # radiologists who call pneumonia in over 25% of their images
SMALL_EFFECT, PATIENT_LIMIT = 0.03, 0.55
SAMPLES = 2000


# --- statistics ---------------------------------------------------------------------------------


def same_group_auroc(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    """AUROC over the pairs whose two images belong to the same group."""
    correct = pairs = 0.0
    for group in np.unique(groups):
        inside = groups == group
        y = labels[inside]
        count = int(y.sum()) * int((~y).sum())
        if count:
            correct += count * auroc_fast(y, scores[inside])
            pairs += count
    return correct / pairs


def bootstrap(statistic, strata: np.ndarray, level: float, samples: int = SAMPLES, seed: int = 0) -> dict:
    """`statistic(index)` gives one value per model; images are resampled within each stratum."""
    members = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    rng = np.random.default_rng(seed)
    observed = np.asarray(statistic(np.arange(len(strata))))
    draws = [
        np.mean(statistic(np.concatenate([rng.choice(m, len(m)) for m in members]))) for _ in range(samples)
    ]
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return {
        "value": float(observed.mean()), "ci_low": float(low), "ci_high": float(high),
        "min_model": float(observed.min()), "max_model": float(observed.max()), "interval_percent": level,
    }  # fmt: skip


def verdict(main: dict, patients: dict) -> str:
    """The table "What counts for or against" of the plan."""
    better = main["ci_low"] > 0 and main["min_model"] > 0
    small = main["ci_high"] < SMALL_EFFECT
    if better and small:
        return "small"
    if better:
        return "for" if patients["ci_high"] < PATIENT_LIMIT else "mixed"
    return "against" if small else "unclear"


# --- facts about the images ---------------------------------------------------------------------


def age_in_years(text: str) -> float:
    """DICOM age such as 003Y or 008M; NaN when it is missing or unreadable."""
    try:
        return int(text[:-1]) / {"Y": 1, "M": 12, "W": 52, "D": 365}[text[-1].upper()]
    except (ValueError, KeyError, IndexError):
        return float("nan")


def read_ages(names) -> np.ndarray:
    import pydicom

    def one(name):
        header = pydicom.dcmread(SOURCE / "train" / f"{name}.dicom", stop_before_pixels=True)
        return age_in_years(str(header.get("PatientAge", "") or ""))

    with ThreadPoolExecutor(8) as workers:
        return np.array(list(workers.map(one, names)))


def reader_letters(pool_readers: pd.Series) -> dict:
    """A to F, from the most to the fewest pool images."""
    return dict(zip(pool_readers.value_counts().index, "ABCDEFGHIJ"))


def facts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool images with radiologist, finding type and age; other-disease images with radiologist."""
    readers = pd.read_csv(SOURCE / "image_labels_train.csv").set_index("image_id")["rad_ID"]
    boxes = pd.read_csv(SOURCE / "annotations_train.csv")
    dense = set(boxes.loc[boxes["class_name"].isin(DENSE), "image_id"])

    pool = outside_table("pool")
    names = pool["Image Index"].str.removesuffix(".png")
    letters = reader_letters(names.map(readers))
    pool["reader"] = names.map(readers).map(letters)
    pool["dense"] = names.isin(dense)
    pool["age"] = read_ages(names)

    other = pd.read_csv(EXTERNAL / "train.csv")
    other = other[other["primary"].isna()].reset_index(drop=True)
    other["reader"] = other["Image Index"].str.removesuffix(".png").map(readers).map(letters)
    if pool["reader"].isna().any() or other["reader"].isna().any():
        raise SystemExit("Some images have no radiologist. Nothing was scored.")
    return pool, other


def unchanged_images(names) -> np.ndarray:
    out = np.empty((len(names), SIZE, SIZE), dtype=np.uint8)
    for i, name in enumerate(names):
        with Image.open(EXTERNAL / "images" / name) as image:
            out[i] = change(image.convert("L"), "original", None, None, None, SIZE)
    return out


# --- comparisons --------------------------------------------------------------------------------


def reader_comparison(labels, readers, scores) -> dict:
    """Same-radiologist pairs minus all pairs."""

    def statistic(index):
        y, r = labels[index], readers[index]
        return [same_group_auroc(y, s[index], r) - auroc_fast(y, s[index]) for s in scores]

    return bootstrap(statistic, strata(readers, labels), 95)


def patient_check(readers, scores) -> dict:
    frequent = np.isin(readers, FREQUENT)
    return bootstrap(lambda i: [auroc_fast(frequent[i], s[i]) for s in scores], readers, 95)


def subgroup_comparison(labels, first, second, readers, scores) -> dict:
    """AUROC of the images in `first` minus those in `second`; also in same-radiologist pairs."""

    def statistic(index):
        a, b = index[first[index]], index[second[index]]
        return [auroc_fast(labels[a], s[a]) - auroc_fast(labels[b], s[b]) for s in scores]

    result = bootstrap(statistic, strata(first, second, labels), 99)
    same = [
        same_group_auroc(labels[first], s[first], readers[first])
        - same_group_auroc(labels[second], s[second], readers[second])
        for s in scores
    ]
    result["same_reader_value"] = float(np.mean(same))
    result["lead"] = bool(result["ci_low"] > 0 and result["min_model"] > 0 and np.mean(same) > 0)
    return result


def strata(*columns) -> np.ndarray:
    """One text key per image from several columns."""
    return np.array(["|".join(map(str, row)) for row in zip(*columns)])


def analyse(pool: pd.DataFrame, scores: dict, all_readers: np.ndarray, all_scores: np.ndarray):
    """Every number of the plan, from [models, images] score arrays."""
    labels, readers = pool["primary"].to_numpy() > 0.5, pool["reader"].to_numpy()
    dense, age = pool["dense"].to_numpy(), pool["age"].to_numpy()
    main = reader_comparison(labels, readers, scores[MAIN])
    patients = patient_check(all_readers, all_scores)
    extra = {
        "dense minus other findings": (~labels | dense, ~labels | ~dense),
        "1 to 5 years minus under 1": ((age >= 1) & (age < 6), age < 1),
    }
    rows = [
        {"comparison": "same radiologist minus all pairs", "images": MAIN, **main},
        {
            "comparison": "same radiologist minus all pairs",
            "images": SECOND,
            **reader_comparison(labels, readers, scores[SECOND]),
        },
        {"comparison": "patient check", "images": SECOND, **patients},
    ]
    for name, (first, second) in extra.items():
        rows.append(
            {
                "comparison": name,
                "images": MAIN,
                **subgroup_comparison(labels, first, second, readers, scores[MAIN]),
            }
        )

    groups = {f"radiologist {r}": readers == r for r in np.unique(readers)}
    groups |= {
        "dense": ~labels | dense,
        "other findings": ~labels | ~dense,
        "under 1 year": age < 1,
        "1 to 5 years": (age >= 1) & (age < 6),
    }
    totals = [
        {
            "group": name, "images": condition,
            "pneumonia": int(labels[keep].sum()), "no_finding": int((~labels[keep]).sum()),
            "auroc": float(np.mean([auroc_fast(labels[keep], s[keep]) for s in values])),
        }
        for condition, values in scores.items() for name, keep in {"all": labels | True, **groups}.items()
    ]  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(totals), verdict(main, patients)


def main():
    out = RESULTS / "readers"
    if (out / "comparisons.csv").exists():
        raise SystemExit("The radiologist test has already been run. It runs only once.")
    print("Reading radiologists, findings and ages", flush=True)
    pool, other = facts()
    print(f"{len(pool)} pool images and {len(other)} images with other diseases", flush=True)
    images = changed_images("pool", [SECOND, MAIN])
    other_images = unchanged_images(other["Image Index"])

    scores = {c: np.empty((len(SEEDS), len(pool))) for c in images}
    other_scores = np.empty((len(SEEDS), len(other)))
    for row, seed in enumerate(SEEDS):
        model = load_model(baseline_checkpoint(seed))
        for condition in images:
            scores[condition][row] = score(model, images[condition])
        other_scores[row] = score(model, other_images)
        print(f"model seed {seed} scored", flush=True)

    print("Computing the intervals", flush=True)
    all_readers = np.concatenate([pool["reader"], other["reader"]])
    all_scores = np.concatenate([scores[SECOND], other_scores], axis=1)
    compared, totals, answer = analyse(pool, scores, all_readers, all_scores)

    out.mkdir(parents=True, exist_ok=True)
    totals.round(4).to_csv(out / "groups.csv", index=False)
    (out / "verdict.json").write_text(json.dumps({"verdict": answer}, indent=2), encoding="utf-8")
    compared.round(4).to_csv(out / "comparisons.csv", index=False)
    print(totals.round(3).to_string(index=False), compared.round(3).to_string(index=False), sep="\n\n")
    print(f"\nVERDICT BY THE WRITTEN RULE: {answer}")


if __name__ == "__main__":
    main()
