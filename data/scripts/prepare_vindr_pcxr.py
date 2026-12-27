"""Convert the VinDr-PCXR DICOM files to 8-bit PNG and build one table per outcome definition.

VinDr-PCXR is a restricted PhysioNet dataset: everything this script reads and writes stays under
data/external/, which is gitignored. Nothing here may be committed or uploaded.

The outcome definitions were fixed before any model was run on this dataset:

- primary: Pneumonia or Brocho-pneumonia (dataset spelling) versus No finding
- pneumonia_only: Pneumonia versus No finding
- versus_all: Pneumonia or Brocho-pneumonia versus every other image, other diseases included

Usage:
    python data/scripts/prepare_vindr_pcxr.py --split test
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

NORMAL = "No finding"
PNEUMONIA = "Pneumonia"
BRONCHOPNEUMONIA = "Brocho-pneumonia"
OUTCOMES = ("primary", "pneumonia_only", "versus_all")


def outcome_columns(labels: pd.DataFrame) -> pd.DataFrame:
    """One column per outcome: 1 = pneumonia, 0 = comparison group, NaN = image not used."""
    normal = labels[NORMAL] > 0
    pneumonia = labels[PNEUMONIA] > 0
    either = pneumonia | (labels[BRONCHOPNEUMONIA] > 0)
    if (normal & either).any():
        raise ValueError("some images are labelled both 'No finding' and pneumonia")
    out = pd.DataFrame({"image_id": labels["image_id"]})
    out["primary"] = np.where(either, 1.0, np.where(normal, 0.0, np.nan))
    out["pneumonia_only"] = np.where(pneumonia, 1.0, np.where(normal, 0.0, np.nan))
    out["versus_all"] = either.astype(float)
    return out


def to_uint8(pixels: np.ndarray, inverted: bool) -> np.ndarray:
    """Scale to 0..255; `inverted` images (MONOCHROME1) are flipped so that air is dark."""
    pixels = pixels.astype(np.float32)
    low, high = float(pixels.min()), float(pixels.max())
    if high <= low:
        raise ValueError("image has no contrast")
    scaled = (pixels - low) / (high - low)
    if inverted:
        scaled = 1.0 - scaled
    return (scaled * 255.0).round().astype(np.uint8)


def convert(job: tuple[Path, Path, int]) -> str | None:
    """Convert one file; return an error message, or None when it worked or was already done."""
    source, target, max_side = job
    if target.exists():
        return None
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    try:
        dicom = pydicom.dcmread(source)
        raw = dicom.pixel_array
        # The first display window stored by the hospital, i.e. what a radiologist would see.
        pixels = apply_voi_lut(apply_modality_lut(raw, dicom), dicom, index=0)
        if pixels.max() <= pixels.min():
            pixels = raw
        image = Image.fromarray(to_uint8(pixels, dicom.PhotometricInterpretation == "MONOCHROME1"))
        image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        partial = target.with_suffix(".tmp")
        image.save(partial, format="PNG")
        partial.replace(target)
    except Exception as error:  # one unreadable file must not stop the rest; it is reported and counted
        return f"{type(error).__name__}: {error}"
    return None


def main():
    parser = argparse.ArgumentParser(description="Prepare VinDr-PCXR for the outside-hospital test.")
    parser.add_argument("--source", type=Path, default=Path("data/external/vindr-pcxr/vindr-pcxr-1.0.0"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/external/vindr-pcxr-prepared"))
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    labels = pd.read_csv(args.source / f"image_labels_{args.split}.csv")
    if labels["image_id"].duplicated().any():
        raise ValueError("an image has more than one label row")
    table = outcome_columns(labels)
    sources = [args.source / args.split / f"{name}.dicom" for name in table["image_id"]]
    missing = sum(not path.exists() for path in sources)
    if missing:
        raise SystemExit(f"{missing} of {len(sources)} images are not downloaded yet.")

    images = args.output_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    table["Image Index"] = table["image_id"] + ".png"
    jobs = [(src, images / name, args.max_side) for src, name in zip(sources, table["Image Index"])]
    with ProcessPoolExecutor(args.workers) as pool:
        errors = list(pool.map(convert, jobs, chunksize=8))
    failed = np.array([error is not None for error in errors])
    for message, count in pd.Series([e for e in errors if e]).value_counts().items():
        print(f"  {count} files failed: {message}")
    table = table[~failed].drop(columns="image_id")
    table.to_csv(args.output_dir / f"{args.split}.csv", index=False)
    print(f"{len(table)} images ready, {int(failed.sum())} failed")
    for outcome in OUTCOMES:
        used = table[outcome].dropna()
        print(f"  {outcome}: {int(used.sum())} pneumonia, {int((used == 0).sum())} comparison images")


if __name__ == "__main__":
    main()
