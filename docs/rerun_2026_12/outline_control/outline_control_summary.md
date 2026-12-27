# Outline control: fixed box versus lung outline

Test-split AUROC of each trained variant when only the named region is kept (rest filled with
mid-gray). Cells are mean ± SD over seeds (min to max). With three seeds the SD is a rough guide,
not an interval. Gray fill pushes outputs toward Pneumonia, so compare AUROC only.

| Condition | baseline | random_background | thorax_only | fixed_box |
|---|---|---|---|---|
| original | 0.9973 ± 0.0011 (0.996-0.998) | 0.9973 ± 0.0006 (0.997-0.998) | 0.9884 ± 0.0035 (0.985-0.992) | 0.9937 ± 0.0006 (0.993-0.994) |
| thorax_only | 0.9879 ± 0.0029 (0.985-0.990) | 0.9968 ± 0.0007 (0.996-0.998) | 0.9977 ± 0.0008 (0.997-0.998) | 0.9949 ± 0.0014 (0.993-0.996) |
| fixed_box | 0.9933 ± 0.0019 (0.992-0.995) | 0.9957 ± 0.0006 (0.995-0.996) | 0.9952 ± 0.0012 (0.994-0.996) | 0.9965 ± 0.0012 (0.995-0.997) |
| outside_fixed_box | 0.9578 ± 0.0070 (0.951-0.965) | 0.9547 ± 0.0106 (0.945-0.966) | 0.7909 ± 0.0406 (0.748-0.828) | 0.8107 ± 0.0347 (0.780-0.848) |
