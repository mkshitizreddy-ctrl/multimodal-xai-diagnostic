# Documentation index

**Start here**

| Document | What it covers |
|---|---|
| [Detailed results](detailed_results.md) | The numbers, intervals and caveats behind the README |
| [Setup and reproduction](reproduce.md) | Training, evaluation and split-building commands |
| [Outside-hospital test](external_test/README.md) | All 12 models on children's X-rays from Vietnam: 0.997 falls to about 0.65 |
| [Cause, repair and heatmaps](outside_repair/README.md) | Why the score falls outside, what local labels repair, and whether the heatmaps follow |
| [Plan of that study](outside_repair/PLAN.md) | The rules, written before the runs |
| [Lung-dependence results](lung_aware_notes.md) | Full image vs lungs only vs fixed box, 3 seeds each |
| [December 2026 rerun](rerun_2026_12/README.md) | All 12 models trained again: what matched and what moved |
| [Latest experiment report](patient_disjoint_dedup_rho_experiment_report_v1.md) | Patient-disjoint, deduplicated split and Grad-CAM checks |
| [Model card](model_card.md) | The model served by the live demo |
| [Ethics statement](ethics_statement.md) | Data source, synthetic vitals, known risks |
| [Architecture](architecture.md) | Model and pipeline design |

**Experiment notes:** [file-property baselines](nonanatomical_baseline_notes.md) ·
[cue perturbations](cue_perturbation_notes.md) · [region probe](region_probe_notes.md) ·
[mask dilation](mask_dilation_notes.md) · [explanation link](explanation_link_notes.md) ·
[augmentation](augmentation_ablation.md) · [published-protocol comparison](potharaju_comparison.md) ·
[latency](benchmark_notes_2026-10-30.md)

**Paper and planning:** [main paper](research_paper_main.tex) · [paper notes](paper_notes.md) ·
[related work](related_work_notes.md) · [references](references.bib) ·
[November research plan](research_plan_2026-11.md)

**Result files**

| Folder | Contents |
|---|---|
| `results/vision_metrics/`, `results/fusion_metrics/` | Test metrics per run |
| `results/localization/` | Grad-CAM lung-overlap measurements per run |
| `results/calibration/` | Calibration tables and reliability diagrams |
| `results/auroc_comparisons/` | Paired AUROC tests |
| `results/explanations/` | Zero-map and counterfactual samples |
| `results/figures/` | Figures made by the notebooks |
| Other folders | One per experiment; the notes above link to them |
