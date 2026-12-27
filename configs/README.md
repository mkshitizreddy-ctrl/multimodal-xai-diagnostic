# Experiment configurations

`data.yaml` holds the class and feature names. Every other file is one training setup.

| Files | Experiment | Split |
|---|---|---|
| `vision_patient_disjoint_dedup_rho_v1_0.yaml` | **Current baseline** (full image) | Patient-disjoint, deduplicated |
| `vision_lung_{thorax_only,fixed_box,random_background}.yaml` | **Lung-dependence comparison** | Patient-disjoint, deduplicated |
| `vision_resize_{pad,center_crop}.yaml` | Resize control | Patient-disjoint, deduplicated |
| `{vision,fusion}_patient_disjoint_dedup_rho_v1_*.yaml` | Synthetic-vitals study | Patient-disjoint, deduplicated |
| `vision_baseline.yaml`, `vision_se.yaml`, `vision_attention_consistency.yaml`, `vision_ac_weight*.yaml`, `vision_label_smoothing*.yaml`, `vision_rotation_zoom.yaml`, `fusion*.yaml` | Earlier studies | Earlier splits; do not compare directly with the rows above |
| `vision_baseline_potharaju_split.yaml` | Published-protocol comparison | The published paper's described split |
| `data_nih_legacy.yaml` | Original NIH plan, reference only | None |

Train the lung-dependence comparison (12 runs, resumable) with `python scripts/run_lung_comparison.py`.
