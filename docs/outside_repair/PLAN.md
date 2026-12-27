# Why does the model fail at the outside hospital, and can it be repaired?

Written on 27 December 2026, before any image of the VinDr-PCXR training split was used. Later changes are
listed at the end with their date and reason.

## What is already known

On the official VinDr-PCXR test split the three `baseline` models (trained on Guangzhou images) fall from
AUROC 0.997 to 0.652 ([results](../external_test/README.md)). Those results led to this plan, so the official
test split is not an untouched test any more. It is used here only as a second check.

## Data

- Images: the VinDr-PCXR training split (7,728 images), `primary` outcome: pneumonia or bronchopneumonia
  against no finding. Images with only other findings are not used.
- 20% of each class is drawn at random (seed 0) as the **hold-out**. The rest is the **pool**.
- The dataset gives no patient numbers, so one child could be in both groups. Pool images that look almost the
  same as a hold-out or official test image (difference hash, at most 8 of 256 bits) are removed.
- The hold-out is opened once, by `src/outside/final_test.py`, after parts 1 and 2 are finished. The script
  refuses to run a second time.

## Part 1: what causes the drop?

No training. The three `baseline` models score the pool images after one change at a time:

| Condition | Change |
|---|---|
| `original` | None |
| `lung_framing` | Cropped so that the lungs sit where they sit in a typical Guangzhou image |
| `centre_framing` | Control: a crop of the same size as `lung_framing`, taken from the image centre |
| `brightness` | Grey levels matched to the average Guangzhou training image |
| `jpeg` | Saved as JPEG at quality 75, as the Guangzhou images are JPEG files |
| `framing_and_brightness` | `lung_framing`, then `brightness` |

Measure: AUROC minus the AUROC of `original`, mean of the three models, paired bootstrap over images (2,000).
Five comparisons are made, so the intervals are 99% intervals. A change counts as a **cause of part of the
drop** only if its interval is above zero and all three models improve. Framing counts as a cause only if
`lung_framing` also beats `centre_framing` in the same way. The condition with the highest mean AUROC is
repeated once on the hold-out.

## Part 2: how many local labels repair it?

Models are retrained on 100, 500 or all pool images. They start either from the Guangzhou `baseline` models or
from general ImageNet weights, with the same architecture.

- Small sets are random draws that keep the natural share of pneumonia. Both starting points get the same draw.
- 100 and 500 images: 9 draws (each Guangzhou model used three times). All images: 3 runs.
- Fixed recipe, no tuning and no early stopping, because choosing the best epoch would need extra labels:
  AdamW, learning rate 1e-4, weight decay 1e-5, cosine schedule, batch size 32, flips and rotations up to 5
  degrees, 300 steps or 10 passes over the data (whichever is more). The last model is used.

**Main comparison:** Guangzhou start minus ImageNet start with 500 images, AUROC on the hold-out, mean of 9 runs,
95% paired bootstrap interval over images. The range over the runs is reported with it.

**Ceiling:** the ImageNet start with all pool images. If this is also low, the labels or the task limit the
score, and the Guangzhou models are only part of the problem.

Also reported: every model on the official test split, and sensitivity at 90% specificity.

## What this cannot show

One outside dataset and one architecture. Part 1 tests only the listed image properties; differences in
patients, disease severity and labelling cannot be separated here.

## Changes to this plan

None.
