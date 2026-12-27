# Can you trust a 0.998 pneumonia classifier?

An explainable-AI study of pneumonia detection in children's chest X-rays. The model scores 0.998 AUROC, so the project asks what that score is really based on.

[![Tests](https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic/actions/workflows/tests.yml/badge.svg)](https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic/actions)

**[Try the live demo](https://multimodal-xai-diagnostic-yhqvbbhkejld2b6jodcvh2.streamlit.app/)** · [Detailed results](docs/detailed_results.md) · [Model card](docs/model_card.md) · [Paper draft](docs/research_paper_main.tex)

> **Research prototype only.** Not clinically validated; do not use it for medical decisions.

## The main finding

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/evidence_dark.svg">
  <img src="docs/assets/evidence_light.svg" alt="Dot chart of test AUROC by what the model was shown. Whole X-ray, lungs only and a fixed centre box all score about 0.997. The file size alone scores 0.980.">
</picture>

- **No single part of the picture is needed.** Models trained on lungs only, or on the same centre box for every child, score as well as the model that sees everything.
- **The label leaks through the file itself.** The file size alone reaches 0.980, without looking at the X-ray.
- **So a high score is not evidence that the model reads pneumonia in the lungs.** These results do not show which cue it uses either.

Each dot in the first two groups is the mean of three training runs. Test set: 1,165 images.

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

## Limitations

- Tabular features (including age, gender, temperature, and SpO₂) are synthetic and intentionally correlated with the target at different signal strengths.
- The dataset is a single pediatric cohort. External validation on independent hospitals and populations has not been performed.
- Patient IDs are available for pneumonia images but not reliably identifiable for Normal images; patient-level separation cannot be fully verified for the Normal class. In the current split, 52 Normal `IM` numbers occur in more than one split (150 images, 37 of them among the 316 Normal test images). These may or may not be the same children.
- AUROC values in the latest experiment are near ceiling, so small numerical differences require caution. DeLong p-values were Holm–Bonferroni-adjusted across the five ρ comparisons, but the bootstrap confidence intervals are unadjusted and all comparisons reuse one test set.
- Grad-CAM and lung-energy fractions are explanatory proxies. Zero heatmaps are a known limitation, and inpainting counterfactuals do not establish causality.
- The lung-dependence analyses use automatic lung masks from a segmenter trained on adult radiographs (visible defects on consolidated lungs), one frozen checkpoint for the interventions, and three seeds for the retraining variants.
- The label is recoverable from file size alone (AUROC 0.980), and the frozen model is sensitive to image framing (padding to a square keeps AUROC but raises its false-negative rate at threshold 0.5 from 1.4% to 29.7%), so performance on images exported differently is unknown.
- This is a research prototype, not a medical device or clinical decision-support tool.

## Ethics and citation

[Ethics statement](docs/ethics_statement.md) · [Model card](docs/model_card.md) · [References](docs/references.bib) · [`CITATION.cff`](CITATION.cff) · MIT License

**M. Kshitiz Reddy** · M.Tech (AI), Bennett University
