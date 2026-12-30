# Can larger images or a chest X-ray start pass the 0.79 limit?

Written on 30 December 2026, before `src/outside/limit_test.py` was run. It follows [`PLAN_3_BABIES.md`](PLAN_3_BABIES.md),
which stays as it is. Later changes are listed at the end with their date and reason.

## What was already known when these rules were written

- The 15 models of the baby test (ImageNet start, 224 x 224 pixels) reach a mean AUROC of 0.792 on pool images they never
  saw: 0.745 under 1 year and 0.791 at 1 to 5 years.
- Same-radiologist pairs add 0.021 for those models.
- A short timing trial used random noise images only. No X-ray was used and no score was computed.

## The two changes

Each is compared with the 15 models of the baby test (the **control**). One thing is changed at a time.

| Name | Change | Everything else |
|---|---|---|
| `chest_start` | Starts from a DenseNet-121 trained on chest X-rays (mostly adults), not on everyday photographs | As the control |
| `large_images` | 448 x 448 pixels, not 224 x 224 | As the control, but with mixed precision and gradient checkpointing, because the graphics card has 8 GB |

- Same images, same five parts, same three divisions, same seeds and same fixed recipe: 15 models for each change, 30 in
  all. No tuning and no early stopping.
- No score is shown until all 30 are finished. The hold-out and the official test split are not used, and no label is
  changed.

**The chest X-ray start** is `densenet121-res224-all` from
[TorchXRayVision](https://github.com/mlmed/torchxrayvision). Its [model card](https://huggingface.co/torchxrayvision/densenet121-res224-all)
lists NIH, PadChest, CheXpert, MIMIC-CXR, Google, OpenI and RSNA, from hospitals in the USA and Spain
([paper](https://arxiv.org/abs/2002.02497), 2020). No Vietnam dataset is among them. The library's 512-pixel model is
**not** used, because its training data include a dataset from Vietnam ("vin"). The weights carry the Apache 2.0 licence. The
X-ray datasets behind them have their own terms.

## Main comparisons

For each change: its AUROC minus the control's, over all pool images. AUROC uses only pairs of images scored by the same
model. Mean of three runs, bootstrap over images (2,000 draws within age group and class). There are two main comparisons,
so the intervals are 97.5% intervals.

| Verdict for a change | Rule |
|---|---|
| `better` | The interval is above zero and all three runs improve |
| `better, but small` | As above, and the whole interval is below 0.02 |
| `no useful gain` | Not better, and the whole interval is below 0.02 |
| `unclear` | Anything else |

**What follows.** If a change is `better`, the one with the larger gain is the candidate fix for one test at a new
hospital. If neither is, these two explanations for the limit lose support, and the labels or the task become more likely
reasons. That would not prove them.

## Extra comparisons

Leads only, with 99% intervals: the gain under 1 year, and the gain on pneumonia without consolidation or diffuse alveolar
opacity (fainter pneumonia, which could disappear in small images).

## What this cannot show

- **That 0.79 is the final limit.** Other models, sizes, recipes or both changes together are not tested.
- **How good the labels are.** Each image has one radiologist.
- **A confirmed fix.** The pool has been used several times, so this is exploratory. The better of two changes also looks a
  little better than it is, because it was picked.

The script can be stopped and restarted while it trains. It computes the results once, saves totals only and then refuses
to run again.

## Changes to this plan

None.
