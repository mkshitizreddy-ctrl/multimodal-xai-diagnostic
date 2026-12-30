# Detailed results

The numbers behind the [README](../README.md) summary. Except for the two outside-hospital sections, everything uses the same 1,165-image test split.

## Outside-hospital test

On the VinDr-PCXR test split (170 pneumonia, 907 no finding) mean AUROC over three runs is 0.652 for whole-X-ray models, 0.651 for lungs only, 0.628 for a fixed centre box and 0.673 when half the training images were lungs only. The main comparison, lungs only minus whole X-ray, is -0.001 (95% interval -0.025 to 0.023). Method, sensitivity and caveats: [`external_test/`](external_test/README.md).

## Cause, repair and heatmaps at the outside hospital

On 1,212 VinDr-PCXR X-rays set aside for one final test, matching framing and brightness raised the mean AUROC of the whole-X-ray models from 0.673 to 0.749 (+0.075, 95% interval 0.040 to 0.111). Retraining on 500 local X-rays gave 0.763 from the original models and 0.708 from ImageNet weights (+0.055, 0.037 to 0.072); all 4,845 gave 0.809 and 0.810. Grad-CAM agreement with radiologists' boxes changed by -0.040 (-0.060 to -0.021) with 500 images, and no heatmap beat one average box (0.945). Tables and limits: [`outside_repair/`](outside_repair/README.md).

## Latest experiment: patient-disjoint, deduplicated evaluation

The latest experiment uses **5,824 unique image contents**, after removing 32 duplicate records from the original 5,856-image dataset. The final split contains 3,727 training, 932 validation, and 1,165 test images. SHA-256 checks found no duplicate image contents across the finalized splits.

### Test AUROC

| Synthetic feature signal (ρ) | Vision-only AUROC | Fusion AUROC | Difference |
|---:|---:|---:|---:|
| 0.00 | 0.997782 | 0.998174 | +0.000391 |
| 0.25 | 0.997782 | 0.999191 | +0.001409 |
| 0.50 | 0.997782 | 0.999825 | +0.002043 |
| 0.75 | 0.997782 | 0.999959 | +0.002177 |
| 1.00 | 0.997782 | 0.999981 | +0.002199 |

Paired DeLong comparisons found no statistically significant difference at ρ = 0 (unadjusted p = 0.455; Holm–Bonferroni-adjusted p = 0.455). The comparisons at ρ = 0.25–1.00 remained significant after Holm–Bonferroni adjustment across the five comparisons (adjusted p ≈ 0.0085, 0.0050, 0.0050, 0.0050 for ρ = 0.25, 0.50, 0.75, 1.00). All five comparisons share the same test set and are not independent replications; the paired-bootstrap confidence intervals in the report are unadjusted.

**Interpretation:** vision-only AUROC stayed constant while fusion AUROC increased as the synthetic signal became more strongly associated with the label. This demonstrates model behavior under controlled synthetic inputs; it does **not** show that real clinical measurements improve diagnosis.

Full methodology, confidence intervals, statistical tests, and artifacts: [`docs/patient_disjoint_dedup_rho_experiment_report_v1.md`](patient_disjoint_dedup_rho_experiment_report_v1.md).

## Explainability findings

- **Grad-CAM:** evaluated on all 1,165 test images. There were 268 zero-valued heatmaps (23.0%): 266/316 Normal images and 2/849 Pneumonia images. In a six-case investigation, zero maps arose because the weighted raw Grad-CAM maps were entirely negative before the standard ReLU step. All 268 zero-map images have a predicted pneumonia probability of 0.134 or lower (mean 0.004). The model has a single Pneumonia output and Grad-CAM explains that output, so a blank map means no region supports a Pneumonia prediction, which is expected for images scored as clearly Normal. The 2 Pneumonia-labelled zero-map images are false negatives (probabilities 0.004 and 0.070).
- **Lung localization:** among 897 nonzero maps, the mean fraction of positive Grad-CAM activation inside segmented lung masks was 0.499 (SD 0.152). This is a localization proxy, not a measure of whether the model focuses on pathology.
- **Counterfactual occlusion:** no prediction flips occurred in a six-image sample. Probability changes reflect sensitivity to the inpainting intervention, not causal proof. This small sample should not be generalized to the full test set.
- **Visualization caveat:** restricting a heatmap to a lung mask changes the displayed explanation; it does not establish that the classifier relied only on lung tissue.

The detailed report links to per-image CSVs and generated artifacts.

## Do the model and its explanations depend on lung content?

Frozen-model and retraining experiments on the same 1,165-image test split (details in [`docs/lung_aware_notes.md`](lung_aware_notes.md) and the paper, Section 8). All are descriptive; intervals are image-level bootstrap intervals. For the frozen-checkpoint audit and cue perturbations, a patient-clustered bootstrap (`src/explain/cluster_bootstrap.py`, `docs/cluster_bootstrap/`) changes interval widths by at most about 5%.

- **Interventions with matched controls.** Keeping only the segmented lungs gives AUROC 0.975, versus 0.937 for a same-shaped displaced region; graying the lungs costs 0.022, versus 0.005 for the displaced region. Lung content is informative, but with the lungs grayed the model still reaches 0.976.
- **Acquisition-only classifiers.** File size alone gives AUROC 0.980 and 18 acquisition features 0.986, against 0.998 for the CNN. The CNN cannot read file size, so this shows the label is recoverable from acquisition properties, not that the CNN uses them.
- **Perturbations.** JPEG recompression and a 2x down-up resample leave AUROC unchanged; histogram equalization lowers it by 0.007; padding to a square keeps AUROC at 0.991 but raises the false-negative rate at the 0.5 threshold from 1.4% to 29.7%.
- **Lung-aware retraining (3 seeds).** A model that sees only the dilated thorax reaches 0.9975 and one that sees only a fixed central box 0.9965, level with the baseline (0.9973). Training on half-masked images did not reduce the signal outside the thorax.
- **Resize control (3 seeds each).** Without stretching, AUROC stays level: 0.9976 ± 0.0007 when the image is padded to a square and 0.9969 ± 0.0004 when only the central square is kept, against 0.9973 ± 0.0011 for the stretched baselines. AUROC is at least 0.988 in each of five aspect-ratio bins for all three. The stretch step, and a visible trace of the original shape, are therefore not what the score depends on. How tightly the chest fills the square can still differ, so acquisition cues are not ruled out.

**Interpretation:** AUROC of about 0.997 is reproduced from several different regions and cues, and no single one is necessary, so the headline AUROC says little about which evidence the model uses. These results do not show that the model reads lung pathology.

Scripts: `src/explain/shortcut_audit.py`, `nonanatomical_baseline.py`, `baseline_discordance.py`, `cue_perturbation.py`, `explanation_link.py`, `region_probe.py`, `lung_aware_eval.py`, `silhouette_baseline.py`, `silhouette_aspect_check.py`, `outline_control_eval.py`, `resize_mode_eval.py`. Lung-aware training uses `configs/vision_lung_*.yaml` (resize controls: `configs/vision_resize_*.yaml`) after `python src/explain/cache_split_masks.py`; `python scripts/run_lung_comparison.py` trains all 12 runs and can be resumed.
