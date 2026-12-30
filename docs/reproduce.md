# Setup, training and reproduction

The [README quick start](../README.md#quick-start) is enough to run the demo. This page is for training and for
reproducing the experiments.

## Setup

`requirements.txt` pins CPU-only PyTorch (the build used by CI and Streamlit Cloud). For GPU training, install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first, then run `pip install -r requirements-local.txt`, which has the same pins without PyTorch.

Dataset preparation scripts expect the source chest X-ray images to be available in the configured data location. Review `configs/data.yaml` and the relevant preparation script before running them. Note that `configs/data.yaml` supplies the label classes and tabular feature names, but the split CSV paths come from each experiment's train config. The latest patient-disjoint, deduplicated experiment uses `configs/*_patient_disjoint_dedup_rho_v1_*.yaml`, which point to their own split CSVs under `data/processed_patient_disjoint_dedup_rho_v1_*/`.

## Common commands

Train the vision baseline:

```bash
python src/train.py --data-config configs/data.yaml --train-config configs/vision_baseline.yaml
```

Train the fusion model:

```bash
python src/train_fusion.py --data-config configs/data.yaml --train-config configs/fusion.yaml
```

Run the test suite:

```bash
python -m pytest -q
```

The most recently recorded full test run passed **179 tests**, with ten third-party deprecation warnings. Run the tests locally to verify your environment. For multi-seed experiments, use separate `--checkpoint-dir` and `--log-dir` values to avoid overwriting outputs. Check the relevant YAML configuration and each script's `--help` before running other experiment variants.

## Reproducing the experiments

> **Status: partly verified.** The steps below follow the order and paths hard-coded in the repository's scripts. On the author's machine, `verify_patient_disjoint_dedup.py` and `verify_patient_disjoint_dedup_rho_variants.py` pass on the existing splits, and training and evaluation of the vision model have been rerun for several seeds. In December 2026 the splits were regenerated from a fresh dataset download, and the test split came out identical to the one behind the published results. The split-generation scripts refuse to overwrite existing output. Run them in order and check each script's `--help` where it has one. Generated data (`data/processed*/`), checkpoints, and logs are not committed to Git.

1. **Base data.** Place the source images in `data/raw/images` and run `data/scripts/prepare_pneumonia_dataset.py` to create `data/processed/`.
2. **Patient-disjoint, deduplicated split** (reads `data/processed`, writes `data/processed_patient_disjoint_dedup_v1`):
   ```bash
   python data/scripts/prepare_patient_disjoint_dedup_dataset.py
   python data/scripts/verify_patient_disjoint_dedup.py
   ```
3. **Synthetic-signal variants** for ρ = 0, 0.25, 0.5, 0.75, 1.0 (writes `data/processed_patient_disjoint_dedup_rho_v1_<ρ>`):
   ```bash
   python data/scripts/make_patient_disjoint_dedup_rho_variants.py
   python data/scripts/verify_patient_disjoint_dedup_rho_variants.py
   python data/scripts/audit_dataset.py
   ```
   The last command checks labels, patient overlap and near-duplicate images, and confirms that the test split matches the published results. It never changes a diagnosis label.
4. **Configs.** The per-ρ YAML files `configs/{vision,fusion}_patient_disjoint_dedup_rho_v1_<ρ>.yaml` are committed; `data/scripts/make_patient_disjoint_dedup_rho_configs.py` regenerates them. Each config sets its own split CSVs, checkpoint directory, and log directory.
5. **Train** (example: ρ = 0; repeat for each ρ). `configs/data.yaml` still supplies the class and feature names:
   ```bash
   python src/train.py --data-config configs/data.yaml --train-config configs/vision_patient_disjoint_dedup_rho_v1_0.yaml
   python src/train_fusion.py --data-config configs/data.yaml --train-config configs/fusion_patient_disjoint_dedup_rho_v1_0.yaml
   ```
   Vision-only training does not use the synthetic features, so the vision-only AUROC is the same across ρ in the reported table.
6. **Compare AUROCs** with `src/verify_auroc_comparison.py` (takes `--checkpoint-a`, `--checkpoint-b`, `--train-config`, `--output-csv`, and defaults to the older `rho_v2` config, so pass the dedup config explicitly).
7. **Explainability.** `src/explain/analyze_gradcam_testset.py` (zero-map diagnostic) and `src/explain/measure_lung_localization.py` take a checkpoint. `src/explain/evaluate_gradcam_faithfulness.py` **requires** `--checkpoint`; use `checkpoints/vision_patient_disjoint_dedup_rho_v1_0/best_model.pth` so it matches the split.
8. **Lung-dependence comparison.** `python src/explain/cache_split_masks.py`, then
   `python scripts/run_lung_comparison.py` (12 runs, resumable), then `src/explain/lung_aware_eval.py` and
   `src/explain/outline_control_eval.py`. The other audit scripts are listed in
   [`lung_aware_notes.md`](lung_aware_notes.md) and [`detailed_results.md`](detailed_results.md).
9. **Figures.** `python scripts/make_figures.py` redraws the README charts and `python scripts/plot_cause.py` the
   cause chart, both from the committed result files.

## Outside-hospital cause, repair and heatmaps

You need your own PhysioNet access to VinDr-PCXR, the prepared test split of the
[outside-hospital test](external_test/README.md) and the three whole-X-ray models. The rules are in
[`outside_repair/PLAN.md`](outside_repair/PLAN.md). Run in this order:

```bash
python data/scripts/prepare_vindr_pcxr.py --split train
python data/scripts/split_vindr_train.py
python src/outside/find_cause.py
python src/outside/repair.py
python src/outside/final_test.py
python src/outside/heatmaps.py
```

`repair.py` trains 42 models and can be stopped and restarted. `final_test.py` and `heatmaps.py` refuse to run when
their result files exist, and those files are committed here. To repeat the study, use your own copy with
`docs/outside_repair/final/` and `docs/outside_repair/heatmaps/` removed.
