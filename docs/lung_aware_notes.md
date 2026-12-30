# Lung-aware training: notes (Step 4)

Descriptive experiment on one dataset (patient-disjoint, deduplicated Kermany split), three seeds per
variant (42, 123, 2024). It asks whether training the DenseNet-121 + CBAM model on lung-masked images
changes how much of the image the model needs. Results: `docs/lung_aware_eval/`
(`lung_aware_summary.md`, per-checkpoint folders). Code: `src/data/lung_masking.py`,
`src/explain/cache_split_masks.py`, `src/explain/lung_aware_eval.py`.

**December 2026 rerun:** the main results were reproduced from scratch, but the thorax-only models' scores
on inputs they were not trained for moved by up to 0.1. See [`rerun_2026_12/`](rerun_2026_12/README.md).

**Outside-hospital test (December 2026):** on children's X-rays from Vietnam the baseline and thorax-only models
both fall to AUROC 0.65, so restricting training to the thorax did not help there. See
[`external_test/`](external_test/README.md). What explains and repairs part of the drop:
[`outside_repair/`](outside_repair/README.md).

## Variants

All variants use the same split, hyperparameters and early-stopping rule; only the data differ. Masks are
the automatic lung segmentation grown by 8 px (Euclidean), applied at 224 px before augmentation. Outside
the mask the image is mid-gray.

- `baseline`: full images.
- `random_background`: each training image is masked with probability 0.5; validation uses full images.
- `thorax_only`: every training and validation image is masked.

Best validation AUROC was 0.9965 to 0.9968 (baseline), 0.9958 to 0.9966 (random_background) and 0.9953 to
0.9966 (thorax_only). Validation does not separate the variants.

## Test-split region probe (AUROC, mean ± SD over 3 seeds, min to max)

| Condition | baseline | random_background | thorax_only |
|---|---|---|---|
| original | 0.9973 ± 0.0011 (0.996-0.998) | 0.9974 ± 0.0005 (0.997-0.998) | 0.9733 ± 0.0157 (0.963-0.991) |
| thorax_only | 0.9879 ± 0.0030 (0.985-0.990) | 0.9972 ± 0.0004 (0.997-0.997) | 0.9975 ± 0.0009 (0.997-0.999) |
| outside_thorax_only | 0.9672 ± 0.0033 (0.964-0.970) | 0.9572 ± 0.0053 (0.951-0.961) | 0.7441 ± 0.0959 (0.685-0.855) |
| outside_thorax_no_margin | 0.8479 ± 0.0286 (0.820-0.877) | 0.8893 ± 0.0195 (0.867-0.902) | 0.8628 ± 0.0343 (0.830-0.899) |
| margin_only_10 | 0.9419 ± 0.0069 (0.934-0.947) | 0.9355 ± 0.0208 (0.914-0.955) | 0.6789 ± 0.0722 (0.602-0.745) |
| center_only_60 | 0.9840 ± 0.0036 (0.981-0.988) | 0.9908 ± 0.0046 (0.986-0.994) | 0.9888 ± 0.0055 (0.983-0.994) |

Per-seed intervals are in the per-checkpoint folders (image-level bootstrap, ignoring patient clustering).
With three seeds the SD is a rough guide, not an interval. The gray fill pushes outputs toward Pneumonia,
so sensitivity and specificity are not comparable across rows; compare AUROC.

## What the numbers show

- A model that sees only the dilated thorax matches the full-image model on test AUROC. The thorax-only
  models reach 0.9975 on masked test images; the baseline reaches 0.9973 on full images. This does not show
  that the thorax-only models read lung tissue: see the silhouette result below.
- Random-background training makes the model read the thorax as well as the full image (0.9972 versus
  0.9879 for the baseline on thorax-only input) but does not remove the outside-thorax signal: outside-thorax
  AUROC is 0.957 versus 0.967, and the margin-only AUROC is 0.936 versus 0.942, both within seed spread.
  Training on full images half the time leaves the other cues available.
- Thorax-only training removes most of the outside signal: outside-thorax AUROC falls to 0.744 (0.796 in the
  December rerun; seed
  range 0.685 to 0.855) and margin-only to 0.679. The one-seed spread is large (seed 2024 differs from the
  other two), so the size of the drop is uncertain.
- The `outside_thorax_no_margin` condition (16% of the image) stays near 0.85 to 0.89 for all three
  variants, including thorax-only models that never saw that region populated. This is not explained here.

## Silhouette baseline: the mask outline predicts the label

A thorax-only model sees the lungs through a gray cut-out. Classifiers that see only the cut-out's shape,
with no pixel intensities, reach (test AUROC, `src/explain/silhouette_baseline.py`,
`docs/silhouette_baseline_patient_disjoint_dedup_rho_v1/`):

| Mask dilation | Area only | Geometry (11 features) | Row/column profiles | 16x16 thumbnail |
|---|---|---|---|---|
| 0 px | 0.611 | 0.890 | 0.934 | 0.946 [0.932, 0.959] |
| 8 px (as in training) | 0.637 | 0.883 | 0.922 | 0.938 [0.923, 0.952] |

The outline therefore carries a strong label signal (0.94) although mask area alone does not (0.61).
Medians: mask area (0 px) 0.364 for Normal, 0.393 for Pneumonia.

Aspect ratio explains part of this. Images are resized to a square, so the original width/height changes
the lungs' apparent shape; the median aspect ratio is 1.236 for Normal and 1.484 for Pneumonia
(`src/explain/silhouette_aspect_check.py`, 0 px, test split):

| Features | Test AUROC |
|---|---|
| aspect ratio only | 0.844 |
| original width, height, aspect | 0.916 |
| silhouette thumbnail | 0.946 |
| silhouette thumbnail + aspect | 0.956 |

Inside aspect-ratio quintiles the silhouette classifier still reaches AUROC 0.81 to 0.96 (the two
highest-aspect bins hold only 16 and 6 Normal images, so those values are noisy). The within-class
correlation of its score with aspect ratio is about +0.3. So the outline carries label information beyond
aspect ratio, whose source (zoom, positioning, acquisition or anatomy) is not identified.

Consequence for the thorax-only result: its 0.9975 AUROC could in principle come partly from the outline,
because the silhouette alone reaches 0.94. The outline control below tests this.

## Outline control: a fixed box that carries no outline

`fixed_box` models were trained and validated on images where every image shows only the same centred
box (72% of each side, area 0.52, matching the mean thorax mask) and the rest is gray. The cut-out is
identical for all images, so it carries no per-image information. Best validation AUROC was 0.9953,
0.9960 and 0.9967 (seeds 42, 123, 2024). Test AUROC, mean ± SD over 3 seeds
(`src/explain/outline_control_eval.py`, `docs/outline_control/`):

| Input shown | baseline | random_background | thorax_only | fixed_box |
|---|---|---|---|---|
| original | 0.9973 ± 0.0011 | 0.9974 ± 0.0005 | 0.9733 ± 0.0157 | 0.9937 ± 0.0006 |
| dilated thorax only | 0.9879 ± 0.0030 | 0.9972 ± 0.0004 | 0.9975 ± 0.0009 | 0.9949 ± 0.0014 |
| fixed box only | 0.9933 ± 0.0019 | 0.9956 ± 0.0016 | 0.9944 ± 0.0019 | 0.9965 ± 0.0012 |
| outside the fixed box | 0.9578 ± 0.0070 | 0.9445 ± 0.0245 | 0.7132 ± 0.0550 | 0.8107 ± 0.0347 |

- The fixed-box models reach 0.9965 on their own input, level with the thorax-only models on theirs
  (0.9975) and with the baseline on full images (0.9973). A per-image lung outline is therefore not
  needed for this AUROC: the image content inside a central box is enough.
- The baseline already reads the fixed box well (0.9933), and every variant reads the box and the thorax
  at 0.988 to 0.998. Together with the region probe, the signal is redundant across the thorax, the
  central box, the outside-thorax region and the margin; no single region is necessary.
- The silhouette does not explain the residual outside signal. Both restricted-view variants never saw
  the outside region populated, yet the fixed-box models reach 0.81 on it (the cut-out is the same for
  every image) against 0.71 for the thorax-only models. This is a model-output observation, not an
  explanation.
- The thorax-only and fixed-box models differ by 0.001 on their own inputs, inside seed spread, so this
  experiment cannot say whether the thorax-only models use the outline at all.

## Resize control: padding and centre crop (3 seeds each)

Retrained with `data.resize_mode: pad` (whole image kept, padded to a square with mid-gray bands, no
stretching), same split and hyperparameters, seeds 42, 123, 2024. Evaluated with
`src/explain/resize_mode_eval.py` and summarised by `resize_mode_summary.py`
(`docs/resize_control/`). Bins are equal-count aspect-ratio quintiles of the original image.

| Mode | Test AUROC (mean ± SD) | Bin 1 | Bin 2 | Bin 3 | Bin 4 | Bin 5 |
|---|---|---|---|---|---|---|
| stretch (baseline) | 0.9973 ± 0.0011 | 0.9979 | 0.9991 | 0.9921 | 0.9891 | 0.9980 |
| pad | 0.9976 ± 0.0007 | 0.9983 | 0.9988 | 0.9918 | 0.9911 | 0.9976 |
| centre crop | 0.9969 ± 0.0004 | 0.9981 | 0.9978 | 0.9886 | 0.9892 | 0.9963 |

Per seed (42, 123, 2024): stretch 0.9978, 0.9961, 0.9982; pad 0.9980, 0.9967, 0.9979; centre crop 0.9967,
0.9967, 0.9974. For padding, the difference of
0.0003 is well inside seed spread, and both modes stay at or above 0.989 in every bin. Removing the stretch
distortion therefore does not change the result. The padding bands still encode the original aspect ratio,
so padding alone does not show that the models ignore it.

`center_crop` (run in December 2026) keeps only the central square: no stretching and no bands, at the price
of losing the image sides. It reaches 0.9969, 0.0004 below stretch and inside seed spread, and at least 0.988
in every bin. A visible trace of the aspect ratio is therefore not needed for this AUROC. How tightly the chest
fills the square can still differ with the original framing, so acquisition cues are not ruled out.

## What it does not show

- Thorax-only models are out of distribution on unmasked images, which is why their `original` AUROC is
  lower (0.973) and has high seed variance. That is not a defect of the models; it only says they were
  not trained for full images.
- The masks come from an automatic segmenter trained on adult radiographs; they were checked on a sample
  (`qc_lung_masks.png`) but not against expert annotation.
- Intervals are image-level bootstrap. A patient-clustered bootstrap of the frozen-checkpoint audit and cue perturbations (`docs/cluster_bootstrap/`) changes widths by at most about 5%; the retraining intervals were not re-run that way, and Normal images are treated as independent. One dataset, one architecture, three seeds.
  Nothing here establishes clinical validity or shows which image evidence a clinician would use.

## Summary

On this split, test AUROC of about 0.997 is reproduced from the dilated thorax alone, from a fixed central
box alone, and (at 0.96) from the outside-thorax region alone. A per-image outline is not required, and no
single image region or cue is necessary. The 0.998 AUROC therefore says little about which evidence the
model uses. It does not show that any of these models reads lung pathology, and it does not support a
claim of clinical validity.

## Next checks

1. Run the frozen-model audit and the cue-perturbation test on the lung-aware checkpoints (optional).
2. Region-probe and outline-control scripts assume stretched images and masks, so they do not apply to the
   padded or cropped models.
