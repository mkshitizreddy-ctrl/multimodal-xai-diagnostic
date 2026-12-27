# December 2026 rerun

All 12 lung-dependence models were trained again from scratch on 27 December 2026, after the earlier
checkpoints and dataset copy had been deleted. The dataset was downloaded again and the splits were rebuilt;
the test split came out identical. Same code settings and seeds (42, 123, 2024) as the November runs.

**This is a reproduction, not new evidence.** Same data, same seeds and same settings show that the results
can be rebuilt. They do not make the findings more general.

## Main results (test AUROC on each model's own input, mean of 3 seeds)

| Model sees | November | December |
|---|---|---|
| Whole X-ray (`baseline`) | 0.9973 ± 0.0011 | 0.9973 ± 0.0011 |
| Lungs only (`thorax_only`) | 0.9975 ± 0.0009 | 0.9977 ± 0.0008 |
| Same centre box (`fixed_box`) | 0.9965 ± 0.0012 | 0.9965 ± 0.0012 |
| Random background, tested on whole X-rays | 0.9974 ± 0.0005 | 0.9973 ± 0.0006 |

The seed-42 baseline came out byte for byte the same as the checkpoint served by the demo (SHA-256
`b622f8c9...7abd7`).

## What did move

Lung masks were computed on the GPU this time. On 8 images compared, they differed from CPU masks by 1 to 18
of 50,176 pixels. The variants that train on masks therefore did not reproduce exactly, and their results on
inputs they were not trained for moved much more than their main result:

| `thorax_only` models tested on | November | December |
|---|---|---|
| Whole X-rays | 0.9733 ± 0.0157 | 0.9884 ± 0.0035 |
| Outside the lungs only | 0.7441 ± 0.0959 | 0.7960 ± 0.0349 |
| Outer 10% frame only | 0.6789 ± 0.0722 | 0.7743 ± 0.0176 |
| Outside the fixed box | 0.7132 ± 0.0550 | 0.7909 ± 0.0406 |

The direction is the same (lungs-only training weakens the outside signal compared with 0.967 for the
baseline), but the size of these numbers is not stable from run to run. Quote them as "roughly 0.7 to 0.8",
not to three decimals. The mask difference is the likely cause, but it was not tested separately.

## Files

`lung_aware_eval/` and `outline_control/` hold the summaries. Per-image files were left out; rerun
`src/explain/lung_aware_eval.py` and `outline_control_eval.py` to rebuild them.
