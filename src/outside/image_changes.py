"""Image changes for the outside-hospital cause test (docs/outside_repair/PLAN.md). Numpy and PIL only."""

import io

import numpy as np
from PIL import Image

CONDITIONS = (
    "original",
    "lung_framing",
    "centre_framing",
    "brightness",
    "jpeg",
    "framing_and_brightness",
)
MIN_LUNG_AREA = 0.05  # below this the mask is not trusted and the image is not cropped


def lung_box(mask: np.ndarray) -> np.ndarray | None:
    """(left, top, right, bottom) of the lung mask as fractions of the image, or None if it is too small."""
    mask = np.asarray(mask) > 0.5
    if mask.mean() < MIN_LUNG_AREA:
        return None
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    height, width = mask.shape
    return np.array(
        [columns[0] / width, rows[0] / height, (columns[-1] + 1) / width, (rows[-1] + 1) / height]
    )


def framing_window(lungs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Crop window that moves `lungs` to the place of `reference`, cut off at the image edges."""
    lungs, reference = np.asarray(lungs, dtype=float), np.asarray(reference, dtype=float)
    size = (lungs[2:] - lungs[:2]) / (reference[2:] - reference[:2])
    start = lungs[:2] - reference[:2] * size
    return np.clip(np.concatenate([start, start + size]), 0.0, 1.0)


def centred_window(window: np.ndarray) -> np.ndarray:
    """Window of the same size around the image centre."""
    half = (window[2:] - window[:2]) / 2
    return np.concatenate([0.5 - half, 0.5 + half])


def crop(image: Image.Image, window: np.ndarray) -> Image.Image:
    width, height = image.size
    left, top, right, bottom = np.round(window * [width, height, width, height]).astype(int)
    return image.crop((left, top, max(right, left + 1), max(bottom, top + 1)))


def grey_histogram(pixels: np.ndarray) -> np.ndarray:
    """Share of pixels at each of the 256 grey levels."""
    return np.bincount(np.asarray(pixels, dtype=np.uint8).reshape(-1), minlength=256) / np.size(pixels)


def match_brightness(pixels: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Change the grey levels so that their distribution follows the `reference` histogram."""
    own = grey_histogram(pixels)
    middle = np.cumsum(own) - own / 2
    levels = np.interp(middle, np.cumsum(reference) - reference / 2, np.arange(256))
    return np.round(levels).astype(np.uint8)[pixels]


def as_jpeg(image: Image.Image, quality: int = 75) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("L")


def change(image: Image.Image, condition: str, lungs, reference_box, reference_histogram, size: int = 224):
    """`image` (grey PIL) after one change, as a size x size uint8 array."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if "framing" in condition and lungs is not None:
        window = framing_window(lungs, reference_box)
        image = crop(image, centred_window(window) if condition == "centre_framing" else window)
    if condition == "jpeg":
        image = as_jpeg(image)
    pixels = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    return match_brightness(pixels, reference_histogram) if "brightness" in condition else pixels
