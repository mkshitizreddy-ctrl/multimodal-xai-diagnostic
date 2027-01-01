# Can You Trust a Near-Perfect Pneumonia Classifier? Shortcuts, Outside-Hospital Failure and Partial Repair in Children's Chest X-Rays

An explainable-AI study of pneumonia detection in children's chest X-rays. On its own test set the model scores 0.997 AUROC. **At another hospital it falls to 0.652** (both are averages of three training runs), and training on the lungs only did not prevent that. Retraining on local X-rays raised the score, but the heatmaps did not show that it had learned to look at the disease.

[![Tests](https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic/actions/workflows/tests.yml/badge.svg)](https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic/actions)

**[Try the live demo](https://multimodal-xai-diagnostic-yhqvbbhkejld2b6jodcvh2.streamlit.app/)** · [Detailed results](docs/detailed_results.md) · [Repair study](docs/outside_repair/README.md) · [Model card](docs/model_card.md) · [Paper draft](docs/research_paper_main.tex)

> **Research prototype only.** Not clinically validated; do not use it for medical decisions.

## 1. The score does not travel

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/transfer_dark.svg">
  <img src="docs/assets/transfer_light.svg" alt="Test AUROC on the model's own dataset and at an outside hospital. Every kind of model falls from about 0.997 to between 0.63 and 0.67.">
</picture>

- **Every model fell from about 0.997 to between 0.63 and 0.67** on 1,077 children's X-rays from Vietnam. Guessing scores 0.5.
- **Lungs-only training did not help.** Its difference from whole-X-ray training was -0.001 (95% interval -0.025 to 0.023).
- **Most pneumonia was missed.** At the original threshold, the whole-X-ray models found 15% of it, against 97% on their own test set.

The outcome and the main comparison were fixed before the test ran. Hospitals also label pneumonia differently, so part of the drop may not be model error. Details: [`docs/external_test/`](docs/external_test/README.md).

## 2. Repair raises the score, not the trust

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/repair_dark.svg">
  <img src="docs/assets/repair_light.svg" alt="On Vietnam X-rays set aside for the final test, AUROC rises from 0.673 to 0.749 with framing and brightness fixed, 0.763 after 500 local X-rays and 0.809 after all 4,845. Heatmap agreement with radiologists' boxes stays below the 0.945 of one average box.">
</picture>

- **Framing and brightness explain part of the drop.** Matching both to the original images raised AUROC from 0.673 to 0.749 without any training. Most of the drop is still unexplained.
- **500 local X-rays gave 0.763, and all 4,845 gave 0.81.** With 500, starting from the original models beat starting from general ImageNet weights by 0.055 (95% interval 0.037 to 0.072). With all of them there was no difference.
- **The main heatmap check got slightly worse.** Agreement with radiologists' boxes changed by -0.040 (95% interval -0.060 to -0.021). A second heatmap method improved, but no heatmap beat one average box used for every child.

These scores come from 1,212 X-rays that were set aside for the end and not used to train or choose anything, with the rules written first. They are not the X-rays of section 1, so the starting score differs (0.673, not 0.652). Details: [`docs/outside_repair/`](docs/outside_repair/README.md).

## 3. The score was never good evidence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/evidence_dark.svg">
  <img src="docs/assets/evidence_light.svg" alt="Dot chart of test AUROC by what the model was shown. Whole X-ray, lungs only and a fixed centre box all score about 0.997. The file size alone scores 0.980.">
</picture>

- **No single part of the picture is needed.** Models trained on lungs only, or on the same centre box for every child, score as well as the model that sees everything.
- **The label leaks through the file itself.** The file size alone reaches 0.980, without looking at the X-ray.
- **So a high score is not evidence that the model reads pneumonia in the lungs.** These results do not show which cue it uses either.

Each dot in the first two groups is the mean of three training runs. Test set: 1,165 images from the original dataset.

## The demo

Choose a sample X-ray and see the score, the heatmap behind it, and what happens when that area is painted over.

![Demo: a sample X-ray with its score, heatmap and masking test](docs/assets/demo.jpg)

## Other results

| Question | Answer |
|---|---|
| Does the heatmap point at the lungs? | About half of it does (mean 0.499), and 23% of images get a blank map |
| Does image framing matter? | Padding images to a square keeps AUROC at 0.991 but raises missed pneumonia from 1.4% to 29.7% |
| Do patient vitals help? | Only as much as we made them: the vitals are synthetic, so this tests the method, not medicine |
| Does the split matter? | Yes. The same kind of model scores 0.960 on the dataset's original test split, so results from different splits are not comparable |

Confidence intervals, statistical tests and caveats: [`docs/detailed_results.md`](docs/detailed_results.md).

## Quick start

No dataset or GPU is needed. The model downloads from Hugging Face on the first run.

```bash
git clone https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic.git
cd multimodal-xai-diagnostic

conda create -n ai_env python=3.11
conda activate ai_env
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The strip at the foot of the page should read "dedup vision (sha256 verified)". Training and full reproduction: [`docs/reproduce.md`](docs/reproduce.md).

## How it works

```text
Chest X-ray ──> DenseNet-121 (+ optional CBAM/SE) ──> image representation ──┐
                                                                            ├─> prediction
Synthetic tabular features ──> tabular encoder ─────────────────────────────┘

Checks: Grad-CAM · lung overlap · painting regions over · file-property baselines · calibration
```

The demo and the main finding use the image-only model.

```text
data/       Dataset preparation and audit scripts
src/        Models, training, evaluation, and explainability code
scripts/    Training launcher and figure script
configs/    YAML experiment configurations (index: configs/README.md)
tests/      Automated tests
dashboard/  Streamlit demo
docs/       Reports and result files (index: docs/README.md)
```

## What should come next

The most important step is a test at a **new hospital**. Every outside X-ray so far comes from one dataset in Vietnam.

| Next step | Why: what the results show so far |
|---|---|
| Confirm the repair at a new hospital | With 100 local X-rays, a public chest X-ray model was a better start than ours by 0.038, but only by 0.021 (-0.003 to 0.045) in a repeat, which is unclear |
| Explain the rest of the drop | Framing and brightness explain only part. Machines and how ill the children were are untested |
| Study babies under 1 year | Models trained in Vietnam score 0.745 on them, against 0.791 at 1 to 5 years |
| Combine larger images with a chest X-ray start | Each helped alone (+0.022 and +0.041). They were not tested together |
| Make heatmaps that earn trust | No heatmap beat one average box. Training with radiologists' boxes is untested |
| Find out which shortcuts the model uses | File size alone scores 0.980, which shows a cue exists, not that the model uses it |
| Set thresholds locally and use real vitals | The old threshold found 15% of the outside pneumonia, and the vitals here are synthetic |

Most of these numbers come from exploratory tests that used the same X-rays many times: [six follow-up tests](docs/outside_repair/README.md#4-six-follow-up-tests-what-helped-and-what-did-not).

## Limitations

- Tabular features (including age, gender, temperature, and SpO₂) are synthetic and intentionally correlated with the target at different signal strengths.
- The models were trained on a single pediatric cohort. The one outside test so far (VinDr-PCXR, Vietnam) shows a large drop. Framing and brightness explain part of it; the effects of patients, severity and labelling cannot be separated.
- Patient IDs are available for pneumonia images but not reliably identifiable for Normal images; patient-level separation cannot be fully verified for the Normal class. In the current split, 52 Normal `IM` numbers occur in more than one split (150 images, 37 of them among the 316 Normal test images). These may or may not be the same children.
- AUROC values in the latest experiment are near ceiling, so small numerical differences require caution. DeLong p-values were Holm–Bonferroni-adjusted across the five ρ comparisons, but the bootstrap confidence intervals are unadjusted and all comparisons reuse one test set.
- Grad-CAM and lung-energy fractions are explanatory proxies. Zero heatmaps are a known limitation, and inpainting counterfactuals do not establish causality.
- The lung-dependence analyses use automatic lung masks from a segmenter trained on adult radiographs (visible defects on consolidated lungs), one frozen checkpoint for the interventions, and three seeds for the retraining variants.
- The label is recoverable from file size alone (AUROC 0.980), and the frozen model is sensitive to image framing (padding to a square keeps AUROC but raises its false-negative rate at threshold 0.5 from 1.4% to 29.7%), so images exported differently may be misread.
- This is a research prototype, not a medical device or clinical decision-support tool.

## Ethics and citation

[Ethics statement](docs/ethics_statement.md) · [Model card](docs/model_card.md) · [References](docs/references.bib) · [`CITATION.cff`](CITATION.cff) · MIT License

**M. Kshitiz Reddy** · M.Tech (AI), Bennett University
