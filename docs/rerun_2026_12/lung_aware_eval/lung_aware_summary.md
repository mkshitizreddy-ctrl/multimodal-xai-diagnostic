# Lung-aware training: region probe across seeds

Test-split AUROC of each trained variant when only the named region is kept (rest filled with
mid-gray). Cells are mean ± SD over seeds (min to max). With three seeds the SD is a rough guide,
not an interval. Gray fill pushes outputs toward Pneumonia, so compare AUROC only.

| Condition | baseline | random_background | thorax_only |
|---|---|---|---|
| original | 0.9973 ± 0.0011 (0.996-0.998) | 0.9973 ± 0.0006 (0.997-0.998) | 0.9884 ± 0.0035 (0.985-0.992) |
| thorax_only | 0.9879 ± 0.0029 (0.985-0.990) | 0.9968 ± 0.0007 (0.996-0.998) | 0.9977 ± 0.0008 (0.997-0.998) |
| outside_thorax_only | 0.9671 ± 0.0033 (0.964-0.970) | 0.9676 ± 0.0042 (0.964-0.972) | 0.7960 ± 0.0349 (0.761-0.831) |
| outside_thorax_no_margin | 0.8473 ± 0.0286 (0.820-0.877) | 0.9046 ± 0.0070 (0.898-0.912) | 0.8460 ± 0.0499 (0.816-0.904) |
| margin_only_10 | 0.9419 ± 0.0069 (0.934-0.947) | 0.9410 ± 0.0089 (0.934-0.951) | 0.7743 ± 0.0176 (0.754-0.786) |
| center_only_60 | 0.9840 ± 0.0036 (0.981-0.988) | 0.9915 ± 0.0018 (0.990-0.993) | 0.9918 ± 0.0030 (0.988-0.994) |
