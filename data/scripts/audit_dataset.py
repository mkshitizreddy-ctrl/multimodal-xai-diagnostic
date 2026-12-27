"""Audit the prepared dataset: labels, patients, duplicates and split membership.

Diagnosis labels are only checked, never changed. Writes to <output-dir>:

- ``manifest.csv``: one row per split image (split, label, subtype named in the file, patient key, size, hash)
- ``cross_split_near_duplicates.csv``: look-alike image pairs that sit in different splits
- ``audit_summary.json``: counts and check results

Patient keys: Pneumonia files carry ``person<ID>``. Normal files carry an ``IM-<ID>`` number that may
identify a patient or study; the dataset does not document this, so Normal overlaps are reported as a
possible leak and not as a confirmed one.

Usage:
    python data/scripts/audit_dataset.py
"""

import argparse
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ("train", "val", "test")
HASH_SIDE = 16  # 16 x 16 = 256-bit difference hash


def subtype_from_name(name: str) -> str:
    """Subtype written in the source file name; ``normal`` when no organism is named."""
    lowered = name.lower()
    for subtype in ("bacteria", "virus"):
        if subtype in lowered:
            return subtype
    return "normal" if "im-" in lowered else "unknown"


def patient_key(name: str) -> str | None:
    """``person<ID>`` for Pneumonia files, ``[NORMAL2-]IM-<ID>`` for Normal files, else None."""
    match = re.search(r"person(\d+)_", name)
    if match:
        return f"person{int(match.group(1))}"
    match = re.search(r"(NORMAL2-)?IM-(\d+)", name)
    return f"{match.group(1) or ''}IM-{match.group(2)}" if match else None


def difference_hash(image: Image.Image, side: int = HASH_SIDE) -> np.ndarray:
    """Boolean vector that says whether brightness rises between neighbouring pixels."""
    small = np.asarray(image.convert("L").resize((side + 1, side), Image.Resampling.BILINEAR), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def near_duplicate_pairs(hashes_a: np.ndarray, hashes_b: np.ndarray, max_distance: int) -> list[tuple]:
    """(index_a, index_b, distance) for every pair within ``max_distance`` differing bits."""
    a, b = hashes_a.astype(np.int32), hashes_b.astype(np.int32)
    distance = a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (a @ b.T)
    return [(int(i), int(j), int(distance[i, j])) for i, j in np.argwhere(distance <= max_distance)]


def label_mismatches(manifest: pd.DataFrame) -> pd.DataFrame:
    """Rows whose 0/1 label disagrees with what the source file name says."""
    expected = manifest["subtype"].map({"bacteria": 1, "virus": 1, "normal": 0})
    return manifest[expected.isna() | (expected != manifest["label"])]


def group_overlap(manifest: pd.DataFrame, label: int) -> dict:
    """Patient keys of one class that appear in more than one split."""
    rows = manifest[manifest["label"] == label].dropna(subset=["patient_key"])
    shared = rows.groupby("patient_key")["split"].nunique()
    keys = shared[shared > 1].index
    affected = rows[rows["patient_key"].isin(keys)]
    return {
        "patient_keys": int(rows["patient_key"].nunique()),
        "keys_in_several_splits": int(len(keys)),
        "images_affected": int(len(affected)),
        "test_images_affected": int((affected["split"] == "test").sum()),
    }


def build_manifest(split_dir: Path, image_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    rows, hashes = [], []
    for split in SPLITS:
        frame = pd.read_csv(split_dir / f"{split}.csv")
        for name, label in zip(frame["Image Index"], frame["Pneumonia"]):
            path = image_dir / str(name)
            with Image.open(path) as image:
                width, height = image.size
                hashes.append(difference_hash(image))
            rows.append(
                {
                    "image": name,
                    "split": split,
                    "label": int(label),
                    "subtype": subtype_from_name(str(name)),
                    "patient_key": patient_key(str(name)),
                    "width": width,
                    "height": height,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return pd.DataFrame(rows), np.stack(hashes)


def main():
    parser = argparse.ArgumentParser(description="Audit labels, patients, duplicates and splits.")
    parser.add_argument("--split-dir", default="data/processed_patient_disjoint_dedup_rho_v1_0")
    parser.add_argument("--image-dir", default="data/raw/images")
    parser.add_argument("--output-dir", default="docs/dataset_audit")
    parser.add_argument("--max-distance", type=int, default=8, help="Bits out of 256 that may differ.")
    parser.add_argument(
        "--reference-test-csv",
        default="docs/shortcut_audit_patient_disjoint_dedup_rho_v1_vision/shortcut_audit_measurements.csv",
        help="Published per-image results, used to confirm that the test split was rebuilt exactly.",
    )
    args = parser.parse_args()

    manifest, hashes = build_manifest(Path(args.split_dir), Path(args.image_dir))
    pairs = []
    for a, b in combinations(SPLITS, 2):
        index_a = np.flatnonzero(manifest["split"] == a)
        index_b = np.flatnonzero(manifest["split"] == b)
        for i, j, distance in near_duplicate_pairs(hashes[index_a], hashes[index_b], args.max_distance):
            first, second = manifest.iloc[index_a[i]], manifest.iloc[index_b[j]]
            pairs.append(
                {
                    "image_a": first["image"],
                    "split_a": a,
                    "label_a": first["label"],
                    "image_b": second["image"],
                    "split_b": b,
                    "label_b": second["label"],
                    "differing_bits": distance,
                }
            )
    pairs = pd.DataFrame(
        pairs, columns=["image_a", "split_a", "label_a", "image_b", "split_b", "label_b", "differing_bits"]
    )

    test_names = manifest.loc[manifest["split"] == "test", "image"].tolist()
    reference = Path(args.reference_test_csv)
    matches = pd.read_csv(reference)["image"].tolist() == test_names if reference.is_file() else None

    summary = {
        "images": int(len(manifest)),
        "by_split_and_label": {
            split: {str(k): int(v) for k, v in group["label"].value_counts().sort_index().items()}
            for split, group in manifest.groupby("split")
        },
        "by_split_and_subtype": {
            split: {k: int(v) for k, v in group["subtype"].value_counts().sort_index().items()}
            for split, group in manifest.groupby("split")
        },
        "label_mismatches": int(len(label_mismatches(manifest))),
        "exact_duplicate_images": int(manifest["sha256"].duplicated().sum()),
        "near_duplicate_pairs_across_splits": int(len(pairs)),
        "near_duplicate_pairs_with_different_labels": int((pairs["label_a"] != pairs["label_b"]).sum()),
        "pneumonia_patients": group_overlap(manifest, 1),
        "normal_im_numbers": group_overlap(manifest, 0),
        "test_split_matches_published_results": matches,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    pairs.to_csv(out_dir / "cross_split_near_duplicates.csv", index=False)
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
