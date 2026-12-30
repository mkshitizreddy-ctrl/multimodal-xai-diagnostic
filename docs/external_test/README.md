# Outside-hospital test: VinDr-PCXR

Do models trained only on the lungs hold up better at another hospital than models trained on the whole
X-ray? **On this test they did not, and every model lost most of its accuracy.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/transfer_dark.svg">
  <img src="../assets/transfer_light.svg" alt="Test AUROC on the model's own dataset and at the outside hospital. All four kinds of model fall from about 0.997 to between 0.63 and 0.67.">
</picture>

Small ticks are the three training runs of each kind of model. These are the models of the
[December 2026 rerun](../rerun_2026_12/README.md), so their own-test scores can differ from earlier tables in the
fourth decimal.

## Data and rules

- **Trained on:** 3,727 children's X-rays from Guangzhou, China (Kermany). Nothing was trained or tuned on
  the outside data.
- **Tested on:** the official test split of [VinDr-PCXR](https://physionet.org/content/vindr-pcxr/1.0.0/),
  1,397 X-rays of children under 10 from Vietnam, labelled by radiologists
  ([Pham et al., 2023](https://doi.org/10.1038/s41597-023-02102-5)).
- **Fixed before the first result:** the outcome definitions, the main comparison (lungs only minus whole
  X-ray, AUROC on the `primary` outcome, mean of three runs) and the bootstrap (2,000 paired resamples of
  images). They were committed with the code before the test ran (commit `e22873f`).
- **Thresholds** come from the Kermany validation images (largest Youden index) and were not adjusted.

| Outcome | Pneumonia group | Comparison group |
|---|---|---|
| `primary` | Pneumonia or bronchopneumonia (170) | No finding (907) |
| `pneumonia_only` | Pneumonia (89) | No finding (907) |
| `versus_all` | Pneumonia or bronchopneumonia (170) | Every other image, other diseases included (1,227) |

## Results (mean ± SD over 3 training runs)

| Trained on | Own test set AUROC | Outside AUROC | Outside sensitivity | Outside specificity |
|---|---|---|---|---|
| Whole X-ray (`baseline`) | 0.997 ± 0.001 | 0.652 ± 0.042 | 0.149 | 0.936 |
| Lungs only (`thorax_only`) | 0.998 ± 0.001 | 0.651 ± 0.008 | 0.165 | 0.943 |
| Same centre box (`fixed_box`) | 0.997 ± 0.001 | 0.628 ± 0.027 | 0.312 | 0.834 |
| Lungs only, half the time (`random_background`) | 0.997 ± 0.001 | 0.673 ± 0.040 | 0.096 | 0.980 |

Difference from the whole-X-ray models on `primary`:

| Comparison | Difference in AUROC | 95% interval | Range over the 3 runs |
|---|---|---|---|
| **Lungs only (main comparison)** | **-0.001** | **-0.025 to 0.023** | -0.053 to 0.046 |
| Lungs only, half the time | 0.021 | 0.005 to 0.038 | -0.039 to 0.106 |
| Same centre box | -0.023 | -0.048 to 0.001 | -0.061 to 0.003 |

- **The main comparison shows no benefit** from training on the lungs only. The interval still allows a
  gain or loss of about 0.025.
- **The gain from `random_background` is not reliable.** These models saw lungs only in a random half of the
  training images and the whole X-ray otherwise. Its interval covers the choice of images, not the choice
  of training run, and one of the three runs went the other way. It was not the main comparison either.
- **At the old threshold the models miss most pneumonia.** The whole-X-ray models find 15% of it outside,
  against 97% on their own test set.
- The other two outcome definitions agree: 0.655 and 0.652 for `pneumonia_only`, 0.645 and 0.642 for
  `versus_all` (whole X-ray, lungs only).
- The model in the live demo (whole X-ray, seed 42) scores 0.612 outside.
- Dropping the 37 Normal images whose ID number also appears in another Kermany split leaves the own-test
  mean AUROC unchanged (0.996 to 0.998), so those images do not explain the high score.

## What it does not show

- **Why the score falls.** A [later study](../outside_repair/README.md) found that framing and brightness explain
  part of it. Hospital, equipment, image export, age range, disease severity and the way
  pneumonia was labelled all differ at once. Part of the drop may be label differences and not model errors.
- **That lung masks are useless.** The segmenter was trained on adult X-rays and probably works less well
  here: 48 of 1,397 masks cover under 10% of the image (2 of 1,165 at home), and the median lung area is
  0.245 against 0.382. Part of the smaller area may be wider framing.
- **Anything general.** One outside dataset, one architecture, three runs per kind of model.

An earlier study found the same kind of drop. [Alam (2026)](https://arxiv.org/abs/2609.05140) trained on the
Guangzhou images and reached 0.742 on VinDr-PCXR with a three-model ensemble, down from 0.976. What this
test adds is the comparison between whole X-ray, lungs only and a fixed box.

## Record of the run

The first launch was stopped early because three of the 1,397 images were still downloading.
It had not produced any scores. Its cached lung masks were deleted and the test was started again on the
complete set. The results above are from that single complete run.

## Files and reproduction

`test/per_model.csv`, `test/summary.csv`, `test/comparisons.csv` and `test/run_info.json` hold totals only.
VinDr-PCXR is a restricted dataset: its images and per-image scores are not in this repository, and you need
your own PhysioNet access.

```bash
python data/scripts/prepare_vindr_pcxr.py --split test
python src/explain/external_eval.py --split test
```
