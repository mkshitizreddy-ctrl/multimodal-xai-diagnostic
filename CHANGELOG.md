# Changelog

All notable changes to this project are documented here, grouped by the
build phase they correspond to.

Tags: `v1.0` and `v2.0` are earlier snapshots (August 2026). `v3.0` marks the state after the
October 2026 patient-disjoint audit. The `v0.x` headings below are internal phase labels, not tags.

## [Unreleased]
- Research: results of the cause, repair and heatmap study (`docs/outside_repair/`). Matching framing and brightness raises hold-out AUROC from 0.673 to 0.749; retraining on 500 local X-rays gives 0.763 and on all 4,845 gives 0.81. The main heatmap check got slightly worse (-0.040, 95% interval -0.060 to -0.021) and no heatmap beat one average box. README, demo, model card and paper updated, with new charts (`repair_*.svg`, `scripts/plot_cause.py`)
- Test fix: the headless demo test now gives Streamlit the full path of the page, which newer Streamlit versions need
- Research: plan and code for finding the cause of the outside-hospital drop and repairing it with local labels (`docs/outside_repair/PLAN.md`, `src/outside/`). Rules written before the VinDr-PCXR training images were used
- Demo fix: the sample pictures were broken on the live site because Streamlit Cloud failed to serve them; they are now written into the page
- Research: outside-hospital results (`docs/external_test/`). On 1,077 VinDr-PCXR test images every kind of model falls from AUROC 0.997 to 0.63-0.67, and lungs-only training gives no benefit over whole X-rays (-0.001, 95% interval -0.025 to 0.023). README, demo, model card and paper updated
- Research: centre-crop resize control (3 seeds), left out in November. Test AUROC 0.9969 ± 0.0004 versus 0.9973 ± 0.0011 for stretch
- Research: all 12 lung-dependence models retrained from scratch (`docs/rerun_2026_12/`). Main results reproduced to within 0.0002 and the seed-42 baseline byte for byte; thorax-only scores on inputs outside its training moved by up to 0.1, so those are now described as unstable
- Demo redesign: samples as pictures, the score on a fixed 0 to 100% bar with the cut-off marked, a three-step explanation (heatmap, outlined region, region painted over), and the study's findings chart. Scores near the ends show as "<0.1%" and ">99.9%", never as exactly 0 or 100
- README rewritten around the main finding, with a chart drawn from the committed results (`scripts/make_figures.py`, light and dark versions) and a new demo picture. Details moved to `docs/detailed_results.md` and `docs/reproduce.md`; no result value changed
- Docs fixes: rotation-and-zoom ablation table filled in from its existing result file (no improvement can be claimed); the published-protocol comparison no longer says that patient overlap explains the whole gap; script descriptions no longer mention the unused NIH dataset
- Removed files nobody used: the NIH plan (config and two scripts), two unlinked example galleries, three one-off Grad-CAM inspection scripts, an October session audit and the outdated demo screenshot. All remain in the Git history (tag `v3.0`)
- Demo: the heatmap now fills its frame (Streamlit's default image rule kept it at 224 px)
- Demo: four sample X-rays from the test split (CC BY 4.0) can be chosen instead of uploading a file, with a headless test of the page
- Docs: README states next to the headline result that patient separation is verified for Pneumonia images only, gives the audit counts for shared Normal numbers, and records that the splits were regenerated from a fresh download
- Reorganization: 144 loose result files moved from `docs/` into `docs/results/<group>/`, with every reference updated; added `docs/README.md` and `configs/README.md` indexes. No result value changed. `benchmark_latency.py` is now in `scripts/` and `inspect_duplicate_images.py` in `data/scripts/`
- Research: outside-hospital test on VinDr-PCXR (`data/scripts/prepare_vindr_pcxr.py`, `src/explain/external_eval.py`), with the outcome definitions and the primary comparison fixed before the first run. Code and tests only; the dataset is restricted and stays out of the repository
- Tooling: `data/scripts/audit_dataset.py` (label, patient-overlap and near-duplicate checks) and `scripts/run_lung_comparison.py` (resumable launcher for the 12 lung-dependence runs), with tests
- Research: patient-clustered bootstrap (`src/explain/cluster_bootstrap.py`, `tests/test_cluster_bootstrap.py`, `docs/cluster_bootstrap/`). Resampling Pneumonia images by patient changes interval widths of the frozen-checkpoint audit and cue perturbations by at most about 5% (width ratio 0.96 to 1.05)
- Research: resize control results (3 seeds). Aspect-preserving padding gives test AUROC 0.9976 ± 0.0007 versus 0.9973 ± 0.0011 for stretch, and at least 0.989 in each aspect-ratio bin; added `src/explain/resize_mode_summary.py`, notes, paper sentence and README bullet
- CI fix: the torchxrayvision lung-segmentation weights download returned an HTML gateway-timeout page on the runner, which broke 5 tests. `lung_segmentation.py` now discards a corrupt cached file, the dependent tests skip (not fail) when the weights are unavailable (`tests/conftest.py`), and the workflow caches `~/.torchxrayvision`
- Research: resize-mode control. `data.resize_mode` (`stretch` default, `pad`, `center_crop`) in `ChestXrayDataset`, configs `vision_resize_pad.yaml` and `vision_resize_center_crop.yaml`, and `src/explain/resize_mode_eval.py` (test AUROC overall and within aspect-ratio quintiles). Code and tests only; results to follow
- Docs: README, model card and research plan updated with the lung-dependence results (intervention audit, acquisition baselines, framing sensitivity, lung-aware retraining) and the plan's step status.
- Paper: new section "Does the Model Depend on Lung Content?" (`docs/research_paper_lung_dependence.tex`) summarising the intervention audit, acquisition-cue baselines, Grad-CAM link and lung-aware training; abstract, limitations and conclusion updated to match.
- Research: lung-aware training (`src/data/lung_masking.py`, `configs/vision_lung_*.yaml`, `src/explain/lung_aware_eval.py`). Training on thorax-only images matches the full-image model (test AUROC 0.9975 versus 0.9973, 3 seeds) and cuts outside-thorax AUROC to 0.74; random-background training leaves it at 0.96; see `docs/lung_aware_notes.md`.
- Research: silhouette baseline (`src/explain/silhouette_baseline.py`, `silhouette_aspect_check.py`). The lung-mask outline alone gives test AUROC 0.94 (mask area alone 0.61), partly but not wholly through aspect ratio, so the thorax-only result cannot be read as lung-tissue evidence; see `docs/lung_aware_notes.md`.
- Research: fixed-box outline control (`fixed_box` mode in `src/data/lung_masking.py`, `src/explain/outline_control_eval.py`). Models that see only the same central box for every image reach test AUROC 0.9965, level with thorax-only (0.9975), so the lung outline is not needed; see `docs/lung_aware_notes.md`.
- Research: region probe (`src/explain/region_probe.py`). The outer 10% frame alone gives AUROC 0.934 and the outside-thorax region 0.964, so the signal is redundant across regions; see `docs/region_probe_notes.md`.
- Research: `--mask-dilation` / `--masks-path` for the shortcut audit and the dilation run (4 and 8 px). With masks covering about half the image the model still reaches AUROC 0.964 without them, so mask defects do not explain the non-lung signal; see `docs/mask_dilation_notes.md`.
- Research: mask QC and Grad-CAM lung-fraction link (`src/explain/explanation_link.py`); lung fraction tracks the drop when lungs are grayed (partial rho -0.63, mask area controlled), about +0.20 beyond a displaced-mask control; see `docs/explanation_link_notes.md`.
- Research: acquisition-cue perturbation test (`src/explain/cue_perturbation.py`). JPEG recompression and texture removal leave CNN AUROC at 0.998; contrast equalisation and square padding lower it by 0.007, and padding shifts the threshold; see `docs/cue_perturbation_notes.md`.
- Research: acquisition-only baselines (`src/explain/nonanatomical_baseline.py`, `baseline_discordance.py`). File size alone gives test AUROC 0.980 versus the CNN's 0.998; see `docs/nonanatomical_baseline_notes.md`.
- Research: `docs/research_plan_2026-11.md` and the frozen-model shortcut audit (`src/explain/shortcut_audit.py`,
  torch-free helpers in `shortcut_audit_utils.py`, 12 tests). Results will be added after the GPU run.
- Research: `docs/related_work_notes.md` (five verified related works) and matching `references.bib` entries.
- Documented why Grad-CAM maps are blank: all 268 zero maps have pneumonia probability <= 0.134, because the
  single Pneumonia output has no positive evidence; clarified the dashboard notice.
- Dashboard now states the model's call at the 0.5 threshold (for example "1.5%, below 0.5: model predicts Normal") instead
  of "top prediction: Pneumonia (1.5%)", and labels the Grad-CAM and counterfactual panels accordingly for low-probability images.
- Dashboard polish: images fill their frames (Grad-CAM panel capped at 560 px), and tiny probabilities show as "<0.1%" instead of "0.0%".

## v3.0 — Audit, consistency and provenance release (Oct 30, 2026)
- Builds on the v0.14 evaluation work below. The live demo (Streamlit Community Cloud) serves the
  patient-disjoint dedup vision checkpoint, verified by SHA-256.
- New `docs/model_card.md` for the served model; README quick start; `CITATION.cff` (MIT licence
  holder corrected from a placeholder to the author).
- Paper, architecture, ethics and deployment docs and notebooks reconciled with the latest
  results; broken Markdown links fixed; duplicate `references.bib` entries removed, so the paper
  builds with no undefined citations.
- Informal GPU latency measurements recorded in `docs/benchmark_notes_2026-10-30.md`; they show no
  reliable fusion-vs-vision difference and no latency claim is made.
- Dashboard header shows `OUTPUT Pneumonia (binary)` instead of a bare class count (1 new test).
- Unused original-split checkpoint removed from the Hugging Face repo.

## v0.14 — Patient-disjoint, deduplicated evaluation and Grad-CAM diagnostics (Oct 24–27, 2026)
- New patient-disjoint split with exact-duplicate removal (`data/scripts/prepare_patient_disjoint_*`,
  `verify_patient_disjoint_dedup*.py`, `inspect_duplicate_images.py`): 5,856 → 5,824 unique image
  contents; 3,727 train / 932 val / 1,165 test. SHA-256 and known pneumonia patient-ID checks found
  no cross-split overlap; Normal-patient identity cannot be verified, so full patient-level
  separation is not claimed.
- Synthetic-vitals signal sweep (rho = 0, 0.25, 0.5, 0.75, 1.0) on the new split, with generated
  vision/fusion configs (`make_patient_disjoint_dedup_rho_configs.py`) and paired comparisons
  (DeLong, paired bootstrap, Holm–Bonferroni adjustment) — see
  `docs/patient_disjoint_dedup_rho_experiment_report_v1.md`. Vision-only AUROC is constant by
  design; fusion AUROC rises with rho. This reflects injected synthetic signal, not clinical benefit.
- Grad-CAM diagnostics on all 1,165 test images: 268 zero-valued maps (266/316 Normal, 2/849
  Pneumonia), traced to raw maps that are entirely negative before the standard ReLU
  (`src/explain/inspect_*gradcam*.py`, `analyze_gradcam_*`).
- Grad-CAM patch-deletion faithfulness evaluation (`src/explain/evaluate_gradcam_faithfulness.py`)
  against a random-patch baseline. A first run used the wrong default checkpoint and was replaced;
  the corrected run (dedup checkpoint, 897 nonzero maps) shows Grad-CAM deletion beating random
  deletion at 5–20% but the difference reversing at 40%. Intervention-specific proxy only.
- `docs/session_audit_2026-10-27.md` and preserved GPU latency utilities
  (`scripts/benchmark_latency.py`, which now takes a required `--cudnn-benchmark` / `--no-cudnn-benchmark`
  flag; it replaces the earlier `benchmark_latency.py` / `benchmark_latency_v2.py` pair). No latency
  results are claimed.
- CI now triggers on `master`, and ruff covers `src/`, `dashboard/`, `tests/`, `data/`, and the
  root-level scripts.
- `evaluate_gradcam_faithfulness.py` now requires `--checkpoint` (its old default pointed at the
  original-split model, which caused the wrong-checkpoint run above).
- Dashboard now serves the patient-disjoint dedup vision model (hosted on Hugging Face Hub). It
  checks the loaded checkpoint's SHA-256 against an expected value and reports
  "sha256 verified" or "UNVERIFIED" in the header, and shows a notice instead of a heatmap or
  counterfactual when Grad-CAM has no positive evidence for an image. 3 new tests (87 total).
- README: reproduction steps for the latest experiment (derived from the scripts; not yet tested
  end to end).
- README shortened and rewritten around the latest experiment; Streamlit demo link fixed.

## v0.13 — Deterministic-seeding reruns; attention-consistency claim downgraded (Oct 3–4, 2026)
- Re-ran CBAM / no-attention (v2) and attention-consistency under consistent deterministic seeding
  (5 seeds). Attention comparisons: AUROC CBAM vs none p=0.147, SE vs none p=0.70, SE vs CBAM
  p=0.117; no significant localization differences (p ≥ 0.18).
- Attention-consistency: AUROC cost confirmed (−0.0317, p=0.036) but the localization gain is no
  longer significant (+0.063, p=0.196; was p=0.038 under mixed seeding). README claim downgraded
  accordingly.

## v0.12 — Reproducibility, SE attention, calibration and published-protocol comparison (Sep 20–29, 2026)
- `src/seeding.py`: deterministic seeding (Python/NumPy/torch, cuDNN deterministic, DataLoader
  workers). A same-seed rerun is now bit-for-bit identical; the earlier divergence was traced to
  unseeded randomness.
- SE attention (`src/models/attention.py`, `use_se` in `vision_encoder.py` / `train.py`) and a
  5-seed CBAM / SE / no-attention comparison.
- Calibration thread: baseline overconfidence (ECE ≈ 0.135), temperature scaling (little help),
  isotonic regression (large AUROC cost), and label smoothing (ECE 0.136 → 0.103 on vision; fusion
  0.135 → 0.112 with no detectable ranking cost). Smoothing sweep (0.05 / 0.1 / 0.2) and paired
  bootstrap comparisons added (`src/fit_temperature.py`, `src/fit_isotonic.py`,
  `src/evaluate_calibration.py`, `src/compare_auroc_paired.py`).
- Comparison with a published split protocol (`docs/potharaju_comparison.md`): on a patient-blind
  split our CBAM model's accuracy rose 86.38% → 96.88% and AUROC 0.960 → 0.997, with 63% of test
  images sharing a patient with training data — suggesting split methodology largely explains
  the gap to published numbers.
- Configurable augmentation and full-metrics evaluation pipeline (`src/evaluate_full_metrics.py`).
- Fixed a test fixture missing the `seed` key after the seeding change.
- CBAM and attention-consistency extended to 5 seeds; effects weakened or changed with more seeds
  (see v0.13 for the final seeded results).

## v0.10 — Fusion explainability, attention-consistency training, weight sweep
- `src/explain/fusion_wrapper.py`: `FusionModelImageWrapper` adapts the
  dual-input fusion model to the single-input interface Grad-CAM and the
  counterfactual explainer expect, so both work on the fusion model
  completely unmodified — closes the gap `docs/architecture.md` had
  flagged since v0.6. `src/explain/generate_fusion_examples.py` and an
  extended `measure_lung_localization.py` (auto-detects checkpoint type)
  followed the same pattern.
- Fusion CBAM result (3 seeds): a genuinely different outcome from vision
  — localization effect vanishes (mean diff ≈ 0.0003, p=0.995) while
  accuracy trends mildly *positive* (opposite direction from vision).
  CBAM's effect is architecture-dependent, not a property of the module
  alone. (The detailed results table that once lived in the README was removed in a later
  rewrite; per-run CSVs are in `docs/` and the summary is in the research paper draft.)
- `src/models/attention_consistency_loss.py` + `src/train_attention_consistency.py`:
  goes beyond CBAM by training the model's own spatial attention toward
  the segmented lung field directly (loss = `1 - lung_energy_fraction`),
  instead of only measuring localization after training. Required
  precomputing lung masks (`data/scripts/precompute_lung_masks.py`) and a
  dataset wrapper (`src/data/lung_mask_dataset.py`) kept fully separate
  from `ChestXrayDataset` to avoid touching 50+ existing tests.
- Attention-consistency result (3 seeds, weight=0.1): the most consistent
  effect in the project — all 3 seeds improved localization (p=0.051),
  with a real but seed-variable accuracy cost (p=0.164, not significant
  at n=3 alone).
- Weight-sensitivity sweep (3 seeds × 3 weights: 0.05/0.1/0.2): a clean,
  monotonic dose-response curve between localization gain and accuracy
  cost, with diminishing localization returns and growing instability at
  higher weights. Confirmed an earlier single unreplicated run at
  weight=0.03 was a genuine outlier, not a real data point.
- 23 new tests total across `test_vision_model.py`,
  `test_attention_consistency_loss.py`, `test_lung_mask_dataset.py`,
  `test_fusion_wrapper.py`, and the extended
  `test_measure_lung_localization.py`

## v0.9 — CBAM attention module
- `src/models/attention.py`: CBAM (channel + spatial attention, Woo et al.
  ECCV 2018), gated behind `use_cbam` config flag on both the vision-only
  and fusion models — added after reading the pneumonia-CXR literature
  (see `docs/architecture.md#attention-module` for the reading list)
- `src/explain/measure_lung_localization.py`: quantifies what fraction of
  a Grad-CAM heatmap's energy falls inside the segmented lung field —
  turns the manual shortcut-learning audit into a measurable number, used
  to check whether CBAM actually improves localization and not just accuracy
- Checkpoints now record `use_cbam` so evaluate/dashboard/explain scripts
  rebuild the right architecture automatically before loading weights
- 10 new tests (`test_attention.py`, `test_measure_lung_localization.py`,
  plus CBAM cases added to `test_vision_model.py`)
- Retrained and benchmarked across 3 seeds (42, 123, 2024) per condition —
  caught and corrected a pseudo-replication mistake in an earlier single-seed
  analysis (image-level p=0.0013 was invalid; images from one model aren't
  independent replicates). Properly replicated result: a non-significant
  trend toward better localization (+0.060 ± 0.076, p=0.31, n=3 seeds) and
  a non-significant trend toward slightly worse accuracy (−0.012 ± 0.014,
  p=0.25). The detailed results table was later removed from the README; see the per-run
  CSVs in `docs/` and the research paper draft.

## v0.8 — Dataset pivot to Chest X-ray Pneumonia
- Switched primary dataset from NIH Chest X-ray14 (~45GB, 14-class) to Kaggle
  Chest X-ray Pneumonia (~2GB, binary) to fit local disk/compute constraints
- `data/scripts/prepare_pneumonia_dataset.py`: downloads images, builds
  patient-grouped train/val splits (test split preserved from source),
  generates synthetic clinical vitals (age, gender, temperature, SpO2)
  correlated with the Pneumonia label to keep the fusion architecture
  genuinely meaningful — clearly disclosed as synthetic throughout the docs
- `configs/data.yaml` updated for the new dataset; original NIH config
  preserved at `configs/data_nih_legacy.yaml` for reference
- No changes required to `src/data/dataset.py`, model code, training loops,
  or explainability modules — validates the original generic design
- Updated ethics statement, architecture doc, and README for the pivot

## v0.7 — Dashboard
- Streamlit dashboard: upload → probabilities → Grad-CAM → counterfactual
- Demo mode fallback when no trained checkpoint is present

## v0.6 — Tabular fusion
- MLP tabular encoder (age, gender, view position)
- Late-fusion multimodal model
- Fusion training/evaluation scripts and ablation notebook

## v0.5 — Counterfactual explainability
- Occlusion-based counterfactual explainer (Grad-CAM → mask → inpaint → re-predict)
- Example figure generation script

## v0.4 — Grad-CAM explainability
- Grad-CAM wrapper around the vision baseline model
- Example overlay generation script

## v0.3 — Vision baseline
- DenseNet-121 multi-label classifier
- Training loop with checkpointing, early stopping, per-epoch metrics logging
- Test-set evaluation with per-class AUROC

## v0.2 — Data pipeline
- NIH Chest X-ray14 download script (Kaggle mirror)
- Preprocessing: patient-level train/val/test splits, multi-hot label encoding
- PyTorch Dataset combining image + tabular features

## v0.1 — Project scaffold
- Repo structure, license, dependencies, initial README
