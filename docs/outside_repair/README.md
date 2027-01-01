# Why the score falls at the outside hospital, and what repairs it

**Local X-rays raised the score, but the heatmaps did not show that the model had learned to look at the
disease.** Matching framing and brightness explained part of the drop. Most of it is still unexplained.

**Six follow-up tests** then looked for the rest. Differences between radiologists explain a small part. Starting from a
public chest X-ray model raised the score when many local X-rays were used. With only 100, its lead over the Guangzhou
start did not clearly repeat. [Jump to the follow-up tests](#4-six-follow-up-tests-what-helped-and-what-did-not).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/repair_dark.svg">
  <img src="../assets/repair_light.svg" alt="Two charts for X-rays set aside for the final test. AUROC rises from 0.673 before repair to 0.749 with framing and brightness fixed, 0.763 after retraining on 500 local X-rays and 0.809 on all 4,845. Agreement of the heatmaps with radiologists' boxes stays below the 0.945 of one average box.">
</picture>

Orange is the outside hospital. Dots are means, and the small ticks in the upper chart are single training runs.
Both charts start from the models trained on Guangzhou X-rays.

The rules were written on 27 December 2026, before any of these X-rays was used, and the experiments ran on
28 December: see [`PLAN.md`](PLAN.md). The final scores come from a **hold-out** of 1,212 X-rays (183 pneumonia,
1,029 no finding) that was kept for the end and not used to train or choose anything.

## 1. Framing and brightness explain part of the drop

The three whole-X-ray models scored 4,845 Vietnam X-rays after one change at a time. Nothing was trained.

![Change in AUROC for each image change, with 99% intervals](cause_chart.png)

| Change to the X-ray | Change in AUROC | 99% interval | Passes the rule? |
|---|---|---|---|
| Lungs moved to their usual place in Guangzhou images | +0.033 | 0.017 to 0.049 | Yes |
| Control: centre crop of the same size | +0.012 | -0.005 to 0.029 | No |
| Brightness matched to Guangzhou images | +0.038 | 0.023 to 0.052 | Yes |
| Saved as JPEG | +0.001 | -0.001 to 0.002 | No |
| Framing and brightness together | +0.059 | 0.031 to 0.086 | Yes |

- **The rule:** the interval is above zero and all three models improve. Moving the lungs must also beat the
  centre crop, and it did (+0.020, 0.006 to 0.034).
- **On the hold-out** both changes together raised AUROC from 0.673 to 0.749 (+0.075, 95% interval 0.040 to
  0.111).
- **Most of the drop remains.** That gain covers about a quarter of the distance back to the 0.997 of the
  original test set. Patients, severity and labelling also differ, and this test cannot separate them.

## 2. Local labels help, and old training helps while labels are few

42 models were retrained with one fixed recipe, starting from the Guangzhou models or from general ImageNet
weights. Hold-out AUROC, mean ± SD over runs:

| Local X-rays used | Guangzhou start | ImageNet start | Difference (95% interval) |
|---|---|---|---|
| None | 0.673 ± 0.015 | not tested | |
| 100 (9 runs) | 0.741 ± 0.013 | 0.667 ± 0.025 | +0.074 (0.054 to 0.095) |
| **500 (9 runs), main comparison** | **0.763 ± 0.023** | **0.708 ± 0.031** | **+0.055 (0.037 to 0.072)** |
| All 4,845 (3 runs) | 0.809 ± 0.008 | 0.810 ± 0.005 | -0.002 (-0.017 to 0.014) |

- **The Guangzhou start won all 9 runs with 500 images**, by 0.016 to 0.079. With all images it made no
  measurable difference.
- **More pneumonia was found.** With 90% of the no-finding X-rays called correctly, the models found 26% of the
  pneumonia before retraining, 44% after 500 local X-rays and 52% after all of them.
- **Even all local X-rays stopped at 0.81 with this recipe.** The labels or the task may limit the score there, so the
  original 0.997 may not be a fair target. Section 4 tries two changes to the recipe.

## 3. The main heatmap check got slightly worse

On 182 pneumonia X-rays of the hold-out, heatmaps were compared with the boxes that radiologists drew.
**Agreement** is the chance that a pixel inside the boxes is hotter than one outside: 0.5 is guessing, 1.0 is
perfect. Guangzhou start:

| Local X-rays used | Grad-CAM (main check) | Input gradient (second method) |
|---|---|---|
| None | 0.467 | 0.730 |
| 100 | 0.399 | 0.828 |
| **500** | **0.427** | 0.828 |
| All 4,845 | 0.449 | 0.856 |
| *One average box for every child* | *0.945* | *0.945* |

- **Main check:** with 500 images Grad-CAM agreement changed by **-0.040** (95% interval -0.060 to -0.021),
  while AUROC rose. Single runs ranged from -0.140 to +0.042.
- **The second method disagrees.** The input gradient improved by 0.098 (0.085 to 0.110). It was not the main
  check, so it does not overturn it.
- **No heatmap beat the average box**, for any model or method. The best one, the ImageNet start with all
  images and the input gradient, reached 0.884. By the rule in the plan, these heatmaps are not useful for
  finding the disease.

## The second check agrees

The official VinDr-PCXR test split (170 pneumonia, 907 no finding) had already been seen in the
[first outside test](../external_test/README.md), so it is only a second check.

| | Hold-out | Official test split |
|---|---|---|
| Framing and brightness fixed, no retraining | +0.075 (0.040 to 0.111) | +0.099 (0.063 to 0.135) |
| Guangzhou minus ImageNet start, 500 images | +0.055 (0.037 to 0.072) | +0.043 (0.022 to 0.063) |
| Grad-CAM agreement after 500 images | -0.040 (-0.060 to -0.021) | -0.038 (-0.059 to -0.017) |

## 4. Six follow-up tests: what helped and what did not

These tests ran from 30 December 2026 to 1 January 2027. Each had its own rules, written before its run. **Tests 1 to 5 are
exploratory:** they use the same 4,845 Vietnam X-rays as sections 1 and 2, called the **pool**, again and again. Test 6 uses
the hold-out and the official test split.

| Test | Question | Verdict by its written rule |
|---|---|---|
| 1. [Radiologists](PLAN_2_LABELS.md) | Do radiologists draw the line in different places? | For, but the effect is small |
| 2. [Babies](PLAN_3_BABIES.md) | Do models trained in Vietnam do better on babies? | Babies are harder, even after local training |
| 3. [Limit](PLAN_4_LIMIT.md) | Can larger images or a chest X-ray start do better? | Both are better |
| 4. [Start](PLAN_5_START.md) | Does a chest X-ray start help without local X-rays? | No useful gain |
| 5. [Few labels](PLAN_6_FEW_LABELS.md) | Does it beat the Guangzhou start with 100 or 500? | Better with 100, unclear with 500 |
| 6. [Repeat](PLAN_7_REPEAT.md) | Does the lead with 100 repeat on other X-rays? | Unclear |

### Looking for the cause

- **Radiologists differ a little.** One radiologist labelled each X-ray. Comparing only X-rays labelled by the same person
  raised AUROC by 0.022 (95% interval 0.007 to 0.037), with framing and brightness fixed. On unchanged X-rays the gain was
  0.010 (-0.006 to 0.026), so that second check did not confirm it.
- **Babies are harder.** Models trained in Vietnam reached 0.745 under 1 year and 0.791 at 1 to 5 years, a gap of 0.046
  (0.009 to 0.086). The Guangzhou children were 1 to 5 years old. But babies did not clearly gain more from local training
  than older children (+0.035, -0.012 to 0.081), so missing babies are not shown to be the cause.

### Looking for a better repair

The **chest X-ray start** is a public model trained on X-rays from other hospitals, mostly of adults
([TorchXRayVision](https://github.com/mlmed/torchxrayvision)). The **photo start** is the general ImageNet start of section 2.

![Change in AUROC for each new training start, with intervals](followup_chart.png)

| Local X-rays used | Scored on | Compared | AUROC | Difference (interval) |
|---|---|---|---|---|
| About 3,900 | Pool | Chest X-ray start vs photo start | 0.832 vs 0.792 | +0.041 (0.025 to 0.057) |
| About 3,900 | Pool | Images of 448 vs 224 pixels | 0.814 vs 0.792 | +0.022 (0.009 to 0.035) |
| None | Pool | Chest X-ray start vs photo start, both then trained in Guangzhou | 0.625 vs 0.661 | -0.036 (-0.064 to -0.009) |
| 100 | Pool | Chest X-ray start vs Guangzhou start | 0.751 vs 0.713 | +0.038 (0.015 to 0.063) |
| 500 | Pool | Chest X-ray start vs Guangzhou start | 0.775 vs 0.759 | +0.017 (-0.003 to 0.038) |
| **100, repeat** | **Hold-out and official test** | **Chest X-ray start vs Guangzhou start** | **0.760 vs 0.739** | **+0.021 (-0.003 to 0.045)** |

The intervals are 97.5% intervals where a test had two main comparisons, and 95% intervals for "None" and for the repeat.
No model was scored on an X-ray it had trained on.

- **The chest X-ray start needs local X-rays.** With none, it did worse than the photo start in five of six pairs of models.
- **Its advantage over the Guangzhou start is not proven.** The repeat found a gain in both groups (+0.011 and +0.031),
  but its interval touches zero and 7 of 9 runs improved, not the 8 that the rule asks for.
- **It did beat the photo start every time local X-rays were few.** In the repeat the gain was 0.085 with 100 (99% interval
  0.050 to 0.119) and 0.070 with 500 (0.040 to 0.102), in all nine runs. This was an extra comparison without a verdict.

**The repeat is not a new hospital.** Its X-rays come from the same Vietnam dataset, and the scores of the Guangzhou and photo
starts on them were known before its rules were written. A set from Dhaka, Bangladesh
([BDCXR-3257](https://doi.org/10.6084/m9.figshare.32086362.v1)) was considered and not used. On 1 January 2027 its page named
no licence, and its images had already been cropped by hand and changed in contrast. Another study also found signs of the
diagnosis in the image borders ([Alam, 2026](https://arxiv.org/abs/2609.05140)).

## 5. A warning for unfamiliar X-rays failed

The demo gives a normal score for any X-ray, even one from another hospital. This test asked if the model could warn the user
that an X-ray is unlike its training images. The rules were written before the run: [`PLAN_8_WARNING.md`](PLAN_8_WARNING.md).
It ran once, on 1 January 2027. Nothing was trained.

**The method.** Each X-ray was compared with the 3,727 Guangzhou training images, using the numbers inside the model. A large
distance to the 10th closest one gave a warning. The level was set on Guangzhou validation images only. A **simple check** used
the same distance, but only on brightness, contrast and shape (width divided by height).

| X-rays that got a warning (model in the demo) | Model's own numbers | Simple check |
|---|---|---|
| Guangzhou test (1,165), false alarms | 5.8% | 4.0% |
| **Vietnam hold-out and official test (2,289)** | **41.6%** | **97.8%** |

| Question | Verdict by the written rule |
|---|---|
| Does it notice the other hospital? | Failed: 41.6%, and the rule asked for 80% |
| Does it beat the simple check? | Failed: 56 points lower (95% interval 52 to 60) |
| Does it catch wrong answers? | Good: AUROC 0.804 (0.788 to 0.818), but see below |

The two other training runs got the same verdicts. They warned on 17% and 46% of the Vietnam X-rays.

**The "good" for the third question is misleading.** In Vietnam, the warning mostly meant "the model said pneumonia":

| Model's answer in Vietnam | X-rays | Got a warning |
|---|---|---|
| Pneumonia, wrong | 440 | 99.8% |
| Pneumonia, right | 141 | 98% |
| Normal, right | 1,496 | 21% |
| Normal, wrong (missed pneumonia) | 212 | 32% |

Most of the "pneumonia" answers were wrong there, so the warning seemed to catch mistakes. But it came just as often when that
answer was right, and it stayed silent for 68% of the missed pneumonia. The plan had a check for this kind of problem, a
comparison of X-rays with the same label. It passed, so it was too weak. The plan also expected most mistakes to be missed
pneumonia. For this model, at its 50% cut-off, most were false pneumonia.

**What follows.** By the written rule the demo gets no warning, and no other method was tried. The simple check noticed the other
hospital, but not the mistakes: it warned on 98% of the right answers and 97% of the wrong ones. It is a lead for a new hospital,
because these Vietnam X-rays had been used before. Which of its three numbers made the difference was not tested.

## What this does not show

- **Why the rest of the score is lost.** Framing, brightness, JPEG saving, radiologists and age were tested. Machines and how
  ill the children were could not be separated.
- **A repair confirmed at a new hospital.** Every outside X-ray here comes from one dataset, used many times.
- **That the better starts read the disease.** No heatmaps were made for the follow-up models.
- **That the repaired model reads the disease.** The two heatmap methods disagree, and neither beats a fixed box.
- **That the boxes are a perfect answer key.** One radiologist drew them for each hold-out X-ray, and they can be
  large.
- **That no child is in both groups.** The dataset gives no patient numbers. X-rays that looked almost the same
  as a hold-out or test image were removed from training to reduce this.
- **Anything general.** One outside dataset and one architecture. Retraining with few local labels has been
  studied before ([Alam, 2026](https://arxiv.org/abs/2609.05140)).

## Files and reproduction

All result folders here hold totals only. VinDr-PCXR is a restricted dataset: its images and per-image
scores are not in this repository, and you need your own [PhysioNet](https://physionet.org/content/vindr-pcxr/1.0.0/)
access. The commands are in [`reproduce.md`](../reproduce.md#outside-hospital-cause-repair-and-heatmaps). Its last
two scripts refuse to run a second time.

The follow-up scripts are `reader_test.py`, `local_age_test.py`, `limit_test.py`, `start_test.py`, `few_labels_test.py` and
`repeat_test.py` in `src/outside/`. Run them in this order, after the commands above. Each refuses to run again while its
results are here (`readers/`, `babies/`, `limit/`, `start/`, `few_labels/`, `repeat/`). `python scripts/plot_followup.py`
redraws the chart of section 4.

The warning test of section 5 is `warning_test.py`, with its totals in `warning/`. It also refuses to run again.
