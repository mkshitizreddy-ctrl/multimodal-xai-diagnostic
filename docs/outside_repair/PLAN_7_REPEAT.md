# Does the chest X-ray start keep its lead on Vietnam images kept apart?

Written on 1 January 2027, before `src/outside/repeat_test.py` was run. It follows
[`PLAN_6_FEW_LABELS.md`](PLAN_6_FEW_LABELS.md), which stays as it is. Later changes are listed at the end with their date
and reason.

## What was already known when these rules were written

- On the pool, with 100 local images, the chest X-ray start reached AUROC 0.751 and the Guangzhou start 0.713: a gain of
  0.038 (97.5% interval 0.015 to 0.063), in nine of nine runs. With 500 images the gain of 0.017 was unclear.
- The `guangzhou` and `imagenet` models were already scored on both image groups used here, in the final test of
  [`PLAN.md`](PLAN.md):

| Mean AUROC, already known | Hold-out | Official test set |
|---|---|---|
| `guangzhou`, 100 images | 0.741 | 0.738 |
| `guangzhou`, 500 images | 0.763 | 0.772 |
| `imagenet`, 100 images | 0.667 | 0.683 |
| `imagenet`, 500 images | 0.708 | 0.728 |

- The `chest` models were **never** scored on these images, and no chest X-ray start was. No choice about them was based
  on these images.

## Two limits, stated before the run

1. **This is not a new hospital.** The images come from the same Vietnam dataset as the training images.
2. **Half of the comparison is known.** The scores in the table above were seen before these rules were written. Both image
   groups were also used in earlier parts of this project, so they are not untouched.

A good result may therefore be called "repeated on separate images of the same dataset", never "confirmed at a new
hospital".

## Images and models

- **Hold-out:** 1,212 images, 183 with pneumonia. **Official test set:** 1,077 images, 170 with pneumonia. Pool images that
  look almost the same as one of these were removed from the pool before any training. Images are used unchanged.
- **Models:** the 54 models of `PLAN_6_FEW_LABELS.md`: three starts, 100 and 500 images, nine runs each. Nothing is trained
  and nothing is chosen.

## Main comparison

AUROC of `chest` minus `guangzhou` with **100** local images, mean of the nine runs. It is computed in each image group by
itself, and the two values are averaged with equal weight. The 95% interval comes from 2,000 bootstrap draws of the images
(within each group and class) and of the nine runs.

| Verdict | Rule |
|---|---|
| `repeated` | The interval is above zero, at least eight of the nine runs improve, and the mean gain is above zero in both groups |
| `not repeated` | The whole interval is below 0.02 |
| `unclear` | Anything else |

If the first and second rule both hold, the verdict is `repeated, but small`.

**What follows.**

- `repeated`: the recipe "public chest X-ray model plus about 100 local labels" is the result to report, with the two limits.
- `not repeated`: the gain on the pool is reported together with this failure, and the recipe is not recommended.
- `unclear`: both results are reported, and the gain is called a lead.

## Extra results

Leads only, with 99% intervals: the same comparison with 500 images, `chest` minus `imagenet` with 100 and 500, and each of
these in each image group. The mean AUROC of every start, size and group is also saved.

**Safety check.** The script first compares the 36 old models with the scores saved by the final test. If any AUROC differs
by more than 0.002, it stops and shows and saves no result.

The script computes the results once, saves totals only and then refuses to run again.

## Changes to this plan

None.
