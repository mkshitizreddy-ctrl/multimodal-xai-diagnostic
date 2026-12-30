# Why the score falls at the outside hospital, and what repairs it

**Local X-rays raised the score, but the heatmaps did not show that the model had learned to look at the
disease.** Matching framing and brightness explained part of the drop. Most of it is still unexplained.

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
- **Even all local X-rays stopped at 0.81.** The labels or the task may limit the score there, so the original
  0.997 may not be a fair target.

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

## What this does not show

- **Why the rest of the score is lost.** Only framing, brightness and JPEG saving were tested.
- **That the repaired model reads the disease.** The two heatmap methods disagree, and neither beats a fixed box.
- **That the boxes are a perfect answer key.** One radiologist drew them for each hold-out X-ray, and they can be
  large.
- **That no child is in both groups.** The dataset gives no patient numbers. X-rays that looked almost the same
  as a hold-out or test image were removed from training to reduce this.
- **Anything general.** One outside dataset and one architecture. Retraining with few local labels has been
  studied before ([Alam, 2026](https://arxiv.org/abs/2609.05140)).

## Files and reproduction

`cause/`, `final/` and `heatmaps/` hold totals only. VinDr-PCXR is a restricted dataset: its images and per-image
scores are not in this repository, and you need your own [PhysioNet](https://physionet.org/content/vindr-pcxr/1.0.0/)
access. The commands are in [`reproduce.md`](../reproduce.md#outside-hospital-cause-repair-and-heatmaps). The last
two scripts refuse to run a second time.
