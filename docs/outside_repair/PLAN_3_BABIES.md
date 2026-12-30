# Do models trained in Vietnam do better on babies?

Written on 30 December 2026, before `src/outside/local_age_test.py` was run. It follows [`PLAN.md`](PLAN.md) and
[`PLAN_2_LABELS.md`](PLAN_2_LABELS.md), which stay as they are. Later changes are listed at the end with their date and
reason.

## What was already known when these rules were written

- On the pool, with framing and brightness fixed, the models trained in Guangzhou reach an AUROC of 0.638 under 1 year
  and 0.719 at 1 to 5 years: an **age gap** of 0.081 (99% interval 0.023 to 0.134). Inside the same radiologist it is
  0.040. The Guangzhou children were 1 to 5 years old.
- Models trained on the whole pool reached 0.81 on the hold-out. Their score by age was never looked at.
- Pool images under 1 year: 313 pneumonia, 1,499 no finding. At 1 to 5 years: 336 and 2,069. No age: 161 images.

**A caution about the starting point.** This question was chosen because the age gap stood out on these same images. A gap
found that way is often too large by chance, which makes the main result below look better than it is.

## Training

- The pool of the first study (4,845 images) is divided into five parts. A model learns from four parts and scores the
  fifth, until every image has been scored by a model that never saw it. This is done three times with different
  divisions: **15 models**.
- Each part has the same share of every mix of age group, diagnosis and radiologist. The 4 pairs of images that look
  almost the same stay in the same part.
- Start: general ImageNet weights, so that nothing comes from Guangzhou. Recipe: the fixed one of the first study, about
  1,220 steps per model. No tuning and no early stopping. Images are unchanged.
- No score is shown until all 15 models are finished. The hold-out and the official test split are not used, and no label
  is changed.

## Comparison

Each new model is compared with a Guangzhou model on the same images (Guangzhou images with framing and brightness fixed,
its best condition). AUROC uses only pairs of images scored by the same model. Results are means of three runs with 95%
bootstrap intervals (2,000 draws within age group and class).

**Question A: do babies gain more?** Gain = AUROC of the Vietnam models minus AUROC of the Guangzhou models. The result is
the gain under 1 year minus the gain at 1 to 5 years.

**Question B: are babies still harder?** AUROC at 1 to 5 years minus AUROC under 1 year, for the Vietnam models alone.

| Answer | Rule | Meaning for the fix |
|---|---|---|
| **A: yes** | Interval above zero, all three runs agree, and the babies' own gain also has its interval above zero | The Guangzhou models lacked something about babies. Next: test adding babies |
| **B: yes** | Interval above zero and all three runs agree | Babies' X-rays or their labels are harder. More of the same training will not be enough |

The verdict is `lacked babies` (only A), `babies harder` (only B), `both`, or `unclear` (neither). "Unclear" does not mean
that age has no effect: the intervals are wide.

## Extra comparisons

Leads only, with 99% intervals: the gain over all images; question B in same-radiologist pairs; and same-radiologist
pairs minus all pairs for the Vietnam models.

## What this cannot show

- **That missing babies caused the drop.** The new models also saw Vietnam's machines, framing and radiologists. A clean
  proof needs models trained with and without babies on equally many images. That is a possible next step.
- **Whether the X-rays or the labels of babies are harder.** Each image has one radiologist.
- **A confirmed result.** The pool has been used before, so this is exploratory.

The script can be stopped and restarted while it trains. It computes the results once, saves totals only and then refuses
to run again.

## Changes to this plan

None.
