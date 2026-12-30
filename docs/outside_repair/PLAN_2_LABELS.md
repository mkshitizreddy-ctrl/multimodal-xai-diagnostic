# Do label differences between radiologists explain part of the remaining drop?

Written on 30 December 2026, before the script `src/outside/reader_test.py` was run. It follows the finished study in
[`PLAN.md`](PLAN.md), which stays as it is. Later changes are listed at the end with their date and reason.

## What was already known when these rules were written

**Scores**, from the finished study: the three `baseline` models reach a mean AUROC of 0.646 on the pool, and 0.706 with
framing and brightness fixed. Models retrained on all pool images reached 0.81 on the hold-out.

**Counts**, made on 30 December from the label files and image headers. No image was scored for them.

- The files name six radiologists. The [dataset paper](https://arxiv.org/abs/2203.10612) says three. Each image was
  labelled by one of them, so agreement cannot be measured directly.
- Share called pneumonia, outside the hold-out: 4.7%, 9.7%, 4.9%, 29.1%, 28.4% and 12.8% for radiologists A to F (ordered
  by the number of pool images). Median age and image size are similar for all six.
- In 86% of the pneumonia and no-finding pairs that make up the AUROC, two different radiologists gave the labels.
- Ranking the pool images only by how often their radiologist calls pneumonia gives an AUROC of 0.699.
- Finding types on the 732 pneumonia images, and age groups: known as totals only.

How the models score inside each radiologist's images, by finding or by age, was **not** known.

## Data

- The **pool** of the first study: 732 pneumonia and 4,113 no finding. Nothing is trained and no label is changed.
- For the patient check only: also the training images with other diseases, which the first study did not use.
- The hold-out and the official test split are not used. Both have been scored before.

## Main comparison

AUROC is the chance that a pneumonia image scores higher than a no-finding image.

- **All pairs:** the usual AUROC.
- **Same-radiologist pairs:** only pairs in which one radiologist labelled both images.

If radiologists draw the line in different places, all pairs mix those lines and same-radiologist pairs do not. The main
result is **same-radiologist pairs minus all pairs**, mean of the three models, with framing and brightness fixed. The
interval is a 95% bootstrap interval (2,000 draws of images within each radiologist and class). Unchanged images are a
second check.

## Patient check

A radiologist who calls more pneumonia may simply have received sicker children. Radiologists D and E call it most often
(over 25%). The check is the chance that an image read by D or E scores higher than one read by the other four, over
**all** their images whatever the label. 0.5 means no sign of a difference between the children.

## What counts for or against

| Verdict | Rule |
|---|---|
| **For** label differences | The main interval is above zero, all three models improve, and the patient check has its whole interval below 0.55 |
| **Mixed** | The first two hold, but the patient check does not. Label and patient differences cannot be separated |
| **Against** | The whole main interval is below 0.03, which is about the gain from framing alone |
| **Unclear** | Anything else |

If both "for" (or "mixed") and "against" fit, the effect is real but small, and it is reported as **small**.

## Extra comparisons

These give leads for the next step, not conclusions. Their intervals are 99%.

- **Type of finding:** AUROC for pneumonia with consolidation or diffuse alveolar opacity minus AUROC for the other
  pneumonia images, against the same no-finding images.
- **Age:** AUROC at 1 to 5 years minus AUROC under 1 year. The Guangzhou children were 1 to 5. Images without an age are left
  out, and children of 6 or more are too few.

Each is a **lead** if its interval is above zero, all three models agree, and the difference is also above zero in
same-radiologist pairs.

## What this cannot show

- **Proof of a cause.** The radiologists were not known to receive images at random, and age, finding and radiologist can
  overlap. The patient check uses weak models, so it can miss a real difference between the children.
- **Errors that a radiologist makes consistently or at random.** Same-radiologist pairs still contain them.
- **Who is right.** No radiologist is treated as the correct one.
- **A confirmed fix.** Everything here is exploratory. A fix needs new data from another hospital.

The script saves totals only, names the radiologists A to F, and refuses to run a second time.

## Changes to this plan

None.
