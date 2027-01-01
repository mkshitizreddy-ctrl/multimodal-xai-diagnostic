# Can the demo notice an X-ray that is unlike its training images?

Written on 1 January 2027, before `src/outside/warning_test.py` was written or run. Later changes are listed at the end with
their date and reason.

## Why

The demo gives a normal score for any X-ray, although this kind of model falls from AUROC 0.997 to 0.652 at another hospital.
This test asks if a warning can tell the user that an X-ray is unfamiliar. One method is tested. If it fails, that is the
result, and no other method is tried. Nothing is trained.

## What was already known when these rules were written

- **The Vietnam images are not fresh.** All of them were used in earlier parts of this project. A good result is therefore
  not proof for a new hospital.
- Framing and brightness differ between the two hospitals ([part 1](README.md#1-framing-and-brightness-explain-part-of-the-drop)),
  so a simple check may already notice the difference.
- The demo model scored AUROC 0.998 on the Guangzhou test images and 0.612 on the official Vietnam test split.
- At the old cut-off this kind of model missed most of the pneumonia in Vietnam. **Most of its mistakes there are missed
  pneumonia**, so a warning that only reacts to pneumonia could look as if it catches mistakes. See question 3.
- No warning score of any kind was computed on any image before these rules were written.

## Images

| Job | Images |
|---|---|
| Known examples | Guangzhou training: 3,727 |
| Setting the warning level | Guangzhou validation only: 932 |
| Counting false alarms | Guangzhou test: 1,165 |
| Counting correct warnings | Vietnam hold-out (1,212) and official test split (1,077): 2,289, of which 353 show pneumonia |

Vietnam images are those of the `primary` outcome: pneumonia or bronchopneumonia against no finding. They are never used to
set the level or to change the method. The 4,845 pool images are not used.

## The warning score

1. The image goes through the model as in the demo (224 x 224 pixels). The average of every feature map is taken at four
   depths: after the last ReLU of each of the first three dense blocks, and at the input of the final layer. This gives 256, 512,
   1,024 and 1,024 numbers.
2. Each of the four lists is scaled to length 1, and they are joined. This is the fingerprint.
3. The warning score is the Euclidean distance to the 10th closest training fingerprint.
4. The warning level is the smallest validation score that leaves at most 5% of the validation images above it. An image gets a
   warning when its score is above the level.

The distance follows [Sun et al. (2022)](https://arxiv.org/abs/2204.06507). Four depths are used because
[Anthony and Kamnitsas (2023)](https://arxiv.org/abs/2309.01488) found that the last layer alone can be weak on chest X-rays.
Joining them in this way is a choice of this project.

**The simple check** uses steps 3 and 4 in the same way, but its fingerprint is only three numbers: average brightness,
contrast (standard deviation of the grey levels) and shape (width divided by height). Each is standardised with the training
images. Width and height in pixels are left out, because our own conversion made the Vietnam files at most 1,024 pixels long.

## Three questions

The verdicts are for the model in the demo (seed 42). The two other training runs (123 and 2024) are reported to show the
spread. Each run has its own fingerprints and level. Intervals are 95% intervals from 2,000 bootstrap draws of the images.

| Question | `good` | `failed` | `unclear` |
|---|---|---|---|
| 1. Does it notice the other hospital? | Warns on at least 80% of the Vietnam images and at most 8% of the Guangzhou test images | Under 50% of Vietnam, or over 10% of Guangzhou | Anything between |
| 2. Does it beat the simple check? | Warns on at least 10 points more Vietnam images, and the interval is above zero | The whole interval is below 10 points | Anything else |
| 3. Does it catch wrong answers? | AUROC of the warning score for wrong against right answers is at least 0.60, and its interval is above 0.50 | The whole interval is below 0.60 | Anything else |

- **Question 2:** both levels are set again in each draw from resampled validation images.
- **Question 3** uses the Vietnam images only. With the Guangzhou images mixed in, a warning would look clever just because
  Vietnam has more mistakes. An answer is wrong when the demo's answer at its 50% cut-off differs from the label.
- **Is it only pneumonia?** Question 3 is repeated inside the pneumonia images, inside the no-finding images, and over all pairs
  of images with the same label. The report shows all three beside the main result. If the interval for pairs with the same label
  is not above 0.50, the report says that the warning may only react to pneumonia.

## What follows

- **Question 1 is `good`:** a warning goes into the demo, after a separate yes to publish. If question 2 is not `good` and the
  simple check also meets the rule of question 1, the demo gets the simple check.
- **Question 1 is `failed` or `unclear`:** no warning is added. The result is reported.
- **The demo may say that the warning is linked to wrong answers** only if question 3 is `good` and the interval for pairs with
  the same label is above 0.50. Otherwise it says that the warning only means "unfamiliar".
- The four sample X-rays in the demo stay, even if one of them gets a false warning.

## Extra results

Leads only: warnings by label, by Vietnam image group and for right and wrong answers, and the AUROC of each score for telling
Vietnam from Guangzhou test images, also within each label.

**Safety check.** The script first compares the three models with their saved scores on the Guangzhou test images and the
official Vietnam test split. If any AUROC differs by more than 0.002, it stops and shows and saves no result.

The script computes the results once, saves totals only and then refuses to run again.

## What this cannot show

- One outside dataset, used before. A third hospital could look more or less familiar.
- The warning may notice how an image was made, and not a medical difference.
- If nearly every Vietnam image gets a warning, the warning cannot separate right from wrong answers there.
- Phone photos, X-rays of adults and pictures that are not X-rays are not tested.

## Changes to this plan

None.
