# Does the chest X-ray start help when there are few local labels?

Written on 1 January 2027, before `src/outside/few_labels_test.py` was run. It follows [`PLAN_5_START.md`](PLAN_5_START.md),
which stays as it is. Later changes are listed at the end with their date and reason.

## What was already known when these rules were written

- **Many local labels:** trained on about 3,900 Vietnam images, the chest X-ray start reached AUROC 0.832 and the
  ImageNet start 0.792 ([`PLAN_4_LIMIT.md`](PLAN_4_LIMIT.md)).
- **No local labels:** the chest X-ray start did not help Guangzhou models in Vietnam (0.625 against 0.661).
- **Few local labels:** on the hold-out, models that first learned on Guangzhou images reached 0.741 with 100 Vietnam
  images and 0.763 with 500. The ImageNet start reached 0.667 and 0.708 ([`PLAN.md`](PLAN.md)). The chest X-ray start was
  not tried with so few images. That is the gap this test fills.

## The models

| Name | What the model knew before the Vietnam images |
|---|---|
| `chest` | `densenet121-res224-all`, the public chest X-ray model of `PLAN_4_LIMIT.md`. No Guangzhou training |
| `guangzhou` | The `baseline` models, trained on Guangzhou X-rays from ImageNet |
| `imagenet` | Everyday photographs only |

- **Nine runs with 100 and nine with 500 Vietnam images per start.** The 36 `guangzhou` and `imagenet` models exist from
  `PLAN.md`. Only the 18 `chest` models are trained.
- In each run all three starts get **the same images** (the draws of `PLAN.md`, with the natural share of pneumonia: 15 of
  100 and 76 of 500), the same order and the same fixed recipe: 300 steps, no tuning, the last model is used.
- No score is shown until all models are finished.

## The images used for scoring

The **pool** images that the run did not use. Images drawn for the 100 or the 500 set of that run are left out, and so are
pool images that look almost the same as one of them (difference hash, at most 8 of 256 bits). So within a run, every
model is scored on the same images and has seen none of them. The hold-out and the official test split are not used.

## Main comparisons

AUROC of `chest` minus `guangzhou`, mean of the nine runs, once with 100 and once with 500 images. Two comparisons are
made, so the intervals are 97.5% intervals. They come from 2,000 bootstrap draws of both the images (within each class)
and the nine runs, so they include the luck of the draw and of training.

| Verdict | Rule |
|---|---|
| `better` | The interval is above zero and at least eight of the nine runs improve |
| `better, but small` | As above, and the whole interval is below 0.02 |
| `worse` | The interval is below zero and at least eight of the nine runs get worse |
| `no useful gain` | None of the above, and the whole interval is below 0.02 |
| `unclear` | Anything else |

**What follows.**

- `better` with 100: the public chest X-ray model is the best start found here, even for a hospital with very few labels.
- `better` with 500 only: the Guangzhou start stays the choice at 100 labels, and the change-over lies between the two.
- `worse`: pneumonia training at another children's hospital is worth more than a general chest X-ray start at that size.
- Anything else: no start is shown to be the better one at that size.

Any recipe chosen this way would still need one confirmation at a new hospital.

## Extra results

- `chest` minus `imagenet` with 100 and with 500 images (99% intervals). A lead only.
- The mean AUROC of every start and size, and the three Guangzhou models without any Vietnam training on the same images.
  They show how much of the way from 0 to about 3,900 labels is covered.

## What this cannot show

- **Why one start wins.** The starts differ in the number of X-rays, the age of the patients and the labels.
- **A confirmed fix.** The pool has been used several times, so this is exploratory.
- **The result of a tuned recipe.** All starts use one recipe, and another one could suit a start better.
- **Nine independent hospitals.** The nine draws come from one pool and can share some images.

The script can be stopped and restarted while it trains. It computes the results once, saves totals only and then refuses
to run again.

## Changes to this plan

None.
