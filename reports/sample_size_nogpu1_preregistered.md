# Normal-calibration sample size and test-FPR transfer

Run date 2026-11-25. This report evaluates how many class-specific normal images are needed to stabilize q95 and q99 thresholds, and whether those thresholds transfer to independent test-normal images. All four combinations are reported separately for each dataset: q95/global, q99/global, q95/max-pooling, and q99/max-pooling.

## Decision criteria

- Nominal false-positive targets are 5% for q95 and 1% for q99.
- Acceptable test-normal FPR is 3%–8% for q95 and 0%–2% for q99.
- Threshold error is measured against the empirical quantile from all training normals and divided by that category-score training standard deviation.
- A class passes the threshold-stability criterion when the 90th percentile of absolute errors across repeated training subsets is at most 0.25 standard deviations. The reported count is the smallest tested sub-full sample size that passes.
- A class demonstrates robust FPR transfer only when its full 95% interval lies inside the acceptable test-FPR range. Point-FPR coverage is shown separately.

The error and FPR thresholds were fixed before the final run. The sample-size grid was refined after checking the available class counts. Each class also has a full-training reference row. Its threshold error is zero by construction, so it is excluded from error-criterion pass counts and is not treated as evidence that a subsample size is sufficient.

## Data and interval method

The analysis used the full ViT-B/16 caches for 15 MVTec AD classes and 12 VisA classes. Both caches record physical GPU 2. This run loaded cached scores on CPU and performed no model inference. It used 1,000 random training-normal subsets without replacement per class and sample size with seed 2026.

For each sampled training threshold, FPR was evaluated on independent test-normal scores. The 95% interval is the outer envelope of the 95% Wilson intervals over test-normal images, using the 2.5th percentile of lower bounds and the 97.5th percentile of upper bounds across the training-subset thresholds. This interval includes calibration-subset variation and finite test-normal sample uncertainty. MVTec has 12–60 test normals per class and VisA has 50–101.

## Calibration counts by class

A numeric entry is the smallest tested sub-full calibration size that met the threshold-error criterion. “Full ref only” means no tested sub-full size passed and the class only met the criterion at its complete training set, which is also the empirical reference. The CSV includes those reference counts and their test FPRs.

### MVTec AD

| Category | Global q95 | Global q99 | Max-pool q95 | Max-pool q99 |
|---|---:|---:|---:|---:|
| bottle | 125 | 150 | 125 | 175 |
| cable | 125 | 200 | 125 | 150 |
| capsule | 175 | 125 | 100 | 215 |
| carpet | 175 | 175 | 175 | 250 |
| grid | 75 | 175 | 125 | 240 |
| hazelnut | 125 | 215 | 175 | 250 |
| leather | 175 | 215 | 215 | 240 |
| metal_nut | 125 | 150 | 125 | 125 |
| pill | 125 | 215 | 215 | 260 |
| screw | 175 | 215 | 175 | 215 |
| tile | 125 | 200 | 175 | 175 |
| toothbrush | 50 | 30 | full ref only (60) | 50 |
| transistor | 100 | 200 | 100 | 200 |
| wood | 215 | 200 | 175 | 240 |
| zipper | 100 | 150 | 75 | full ref only (240) |

### VisA

| Category | Global q95 | Global q99 | Max-pool q95 | Max-pool q99 |
|---|---:|---:|---:|---:|
| candle | 125 | 500 | 200 | 650 |
| capsules | 100 | 375 | 325 | 540 |
| cashew | 175 | 350 | 175 | 260 |
| chewinggum | 175 | 225 | 240 | 325 |
| fryum | 125 | 275 | 125 | 375 |
| macaroni1 | 300 | 450 | 250 | 650 |
| macaroni2 | 125 | 325 | 200 | 400 |
| pcb1 | 215 | 375 | 200 | 650 |
| pcb2 | 250 | 225 | 260 | 450 |
| pcb3 | 225 | 500 | 225 | 750 |
| pcb4 | 350 | 540 | 300 | 800 |
| pipe_fryum | 275 | 325 | 260 | 300 |

## Results across sample sizes

The table shows representative points from the full sample-size grid. Error values are the median across classes of the class median absolute error and the 90th percentile across classes of each class’s 90th-percentile absolute error, both in training-score standard deviations. Test-FPR intervals are the median class-level lower and upper bounds. The point-FPR and interval columns count classes among the eligible classes at that sample size.

### MVTec AD

| N | Score | Eligible classes | Error median / class-p90 | Threshold-error passes | Mean class-median test FPR | Median class 95% FPR interval | Point FPR in range | Full interval in range |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | global q95 | 15/15 | 0.165 / 0.589 | 1/15 | 0.115 | [0.008, 0.372] | 4/15 | 0/15 |
| 50 | global q99 | 15/15 | 0.339 / 1.040 | 1/15 | 0.044 | [0.000, 0.284] | 5/15 | 0/15 |
| 50 | maxpool q95 | 15/15 | 0.217 / 0.679 | 0/15 | 0.068 | [0.005, 0.318] | 5/15 | 0/15 |
| 50 | maxpool q99 | 15/15 | 0.402 / 1.452 | 1/15 | 0.034 | [0.000, 0.236] | 6/15 | 0/15 |
| 100 | global q95 | 14/15 | 0.114 / 0.402 | 3/14 | 0.111 | [0.021, 0.324] | 5/14 | 0/14 |
| 100 | global q99 | 14/15 | 0.167 / 0.790 | 0/14 | 0.046 | [0.001, 0.234] | 5/14 | 0/14 |
| 100 | maxpool q95 | 14/15 | 0.124 / 0.423 | 3/14 | 0.056 | [0.005, 0.239] | 6/14 | 0/14 |
| 100 | maxpool q99 | 14/15 | 0.238 / 1.388 | 0/14 | 0.026 | [0.000, 0.159] | 8/14 | 0/14 |
| 200 | global q95 | 14/15 | 0.031 / 0.203 | 13/14 | 0.101 | [0.023, 0.287] | 5/14 | 0/14 |
| 200 | global q99 | 14/15 | 0.054 / 0.311 | 10/14 | 0.037 | [0.001, 0.206] | 7/14 | 0/14 |
| 200 | maxpool q95 | 14/15 | 0.030 / 0.273 | 11/14 | 0.056 | [0.007, 0.227] | 6/14 | 0/14 |
| 200 | maxpool q99 | 14/15 | 0.081 / 0.563 | 5/14 | 0.022 | [0.000, 0.155] | 9/14 | 0/14 |
| 400 | global q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 400 | global q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 400 | maxpool q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 400 | maxpool q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 800 | global q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 800 | global q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 800 | maxpool q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 800 | maxpool q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 900 | global q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 900 | global q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 900 | maxpool q95 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |
| 900 | maxpool q99 | 0/15 | — | 0/0 | — | — | 0/0 | 0/0 |

### VisA

| N | Score | Eligible classes | Error median / class-p90 | Threshold-error passes | Mean class-median test FPR | Median class 95% FPR interval | Point FPR in range | Full interval in range |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | global q95 | 12/12 | 0.215 / 0.572 | 0/12 | 0.063 | [0.004, 0.272] | 9/12 | 0/12 |
| 50 | global q99 | 12/12 | 0.340 / 0.953 | 0/12 | 0.020 | [0.000, 0.174] | 8/12 | 0/12 |
| 50 | maxpool q95 | 12/12 | 0.245 / 0.610 | 0/12 | 0.069 | [0.003, 0.244] | 8/12 | 0/12 |
| 50 | maxpool q99 | 12/12 | 0.483 / 1.101 | 0/12 | 0.013 | [0.000, 0.162] | 10/12 | 0/12 |
| 100 | global q95 | 12/12 | 0.145 / 0.414 | 1/12 | 0.056 | [0.004, 0.226] | 9/12 | 0/12 |
| 100 | global q99 | 12/12 | 0.247 / 0.674 | 0/12 | 0.015 | [0.000, 0.135] | 9/12 | 0/12 |
| 100 | maxpool q95 | 12/12 | 0.179 / 0.448 | 0/12 | 0.063 | [0.003, 0.200] | 8/12 | 0/12 |
| 100 | maxpool q99 | 12/12 | 0.327 / 0.937 | 0/12 | 0.010 | [0.000, 0.136] | 11/12 | 0/12 |
| 200 | global q95 | 12/12 | 0.096 / 0.313 | 6/12 | 0.053 | [0.007, 0.174] | 8/12 | 0/12 |
| 200 | global q99 | 12/12 | 0.150 / 0.480 | 0/12 | 0.010 | [0.000, 0.093] | 11/12 | 0/12 |
| 200 | maxpool q95 | 12/12 | 0.092 / 0.304 | 5/12 | 0.060 | [0.008, 0.167] | 8/12 | 0/12 |
| 200 | maxpool q99 | 12/12 | 0.228 / 0.665 | 0/12 | 0.008 | [0.000, 0.084] | 12/12 | 0/12 |
| 400 | global q95 | 12/12 | 0.050 / 0.191 | 12/12 | 0.052 | [0.013, 0.150] | 10/12 | 0/12 |
| 400 | global q99 | 12/12 | 0.052 / 0.317 | 7/12 | 0.007 | [0.000, 0.087] | 11/12 | 0/12 |
| 400 | maxpool q95 | 12/12 | 0.056 / 0.209 | 12/12 | 0.059 | [0.011, 0.161] | 8/12 | 0/12 |
| 400 | maxpool q99 | 12/12 | 0.096 / 0.475 | 4/12 | 0.008 | [0.000, 0.071] | 12/12 | 0/12 |
| 800 | global q95 | 7/12 | 0.015 / 0.106 | 7/7 | 0.063 | [0.034, 0.137] | 7/7 | 0/7 |
| 800 | global q99 | 7/12 | 0.021 / 0.156 | 7/7 | 0.009 | [0.000, 0.070] | 6/7 | 0/7 |
| 800 | maxpool q95 | 7/12 | 0.026 / 0.085 | 7/7 | 0.057 | [0.016, 0.137] | 6/7 | 0/7 |
| 800 | maxpool q99 | 7/12 | 0.022 / 0.155 | 7/7 | 0.009 | [0.002, 0.054] | 7/7 | 0/7 |
| 900 | global q95 | 7/12 | 0.002 / 0.015 | 4/4 | 0.063 | [0.034, 0.137] | 7/7 | 0/7 |
| 900 | global q99 | 7/12 | 0.001 / 0.003 | 4/4 | 0.009 | [0.000, 0.037] | 6/7 | 0/7 |
| 900 | maxpool q95 | 7/12 | 0.003 / 0.025 | 4/4 | 0.057 | [0.028, 0.125] | 6/7 | 0/7 |
| 900 | maxpool q99 | 7/12 | 0.002 / 0.004 | 4/4 | 0.009 | [0.002, 0.054] | 7/7 | 0/7 |

MVTec has no category with at least 400 training normals, so its common-grid coverage is zero above 391. The full grid is in the JSON and `sample_size_aggregate.csv`. The category-by-size CSVs include signed and absolute threshold-error distributions, test-FPR point estimates, and a 95% interval for every class and sample size. `required_sample_sizes.csv` contains the first sub-full passing count and the full-reference result for each class, score definition, and quantile.

## Interpretation

At 200 calibration images, MVTec threshold error passed in 13/14 eligible classes for global q95, 10/14 eligible classes for global q99, 11/14 eligible classes for maxpool q95, 5/14 eligible classes for maxpool q99. VisA passed in 6/12 eligible classes for global q95, 0/12 eligible classes for global q99, 5/12 eligible classes for maxpool q95, 0/12 eligible classes for maxpool q99.
Across categories with a sub-full pass, the first passing counts range from 30 to 260 for MVTec and 100 to 800 for VisA. The median of those class-specific counts by score/quantile combination ranges from 125 to 215 for MVTec and 195 to 495 for VisA. The class-specific table gives the count for every category. Full-reference-only cases are marked separately.
At every tested sample size, zero classes in either dataset have a full 95% FPR interval contained in the acceptable range. Point estimates often fall inside the target bands, especially for VisA q99, but none of those point estimates alone establishes class-wise transfer under the interval rule. At 200 images, class point-FPR coverage is 5/14, 7/14, 6/14, and 9/14 for MVTec global q95, global q99, max-pooled q95, and max-pooled q99. For VisA, it is 8/12, 11/12, 8/12, and 12/12, respectively. The intervals remain wide because each class has a limited independent test-normal set. More calibration images reduce threshold-estimation error but cannot remove train/test score-distribution differences.

At each class's first sub-full passing calibration count, or its full reference count when no sub-full size passes, point FPR falls inside the target range for 5/15, 9/15, 6/15, and 9/15 MVTec classes for global q95, global q99, max-pooled q95, and max-pooled q99. The corresponding VisA counts are 10/12, 11/12, 8/12, and 12/12. Full 95% interval containment remains 0 classes in each case.

## Files

- [Protocol](sample_size_protocol.md)
- [Summary across sample sizes](../artifacts/sample_size_nogpu1_preregistered/sample_size_summary.json)
- [Flat summary by sample size](../artifacts/sample_size_nogpu1_preregistered/sample_size_aggregate.csv)
- [Per-class required calibration counts](../artifacts/sample_size_nogpu1_preregistered/required_sample_sizes.csv)
- [MVTec per-category results](../artifacts/sample_size_nogpu1_preregistered/mvtec_sample_size.csv)
- [VisA per-category results](../artifacts/sample_size_nogpu1_preregistered/visa_sample_size.csv)
- [MVTec threshold-error plot](../artifacts/sample_size_nogpu1_preregistered/mvtec_sample_size_error.png)
- [MVTec test-FPR plot](../artifacts/sample_size_nogpu1_preregistered/mvtec_sample_size_test_fpr.png)
- [VisA threshold-error plot](../artifacts/sample_size_nogpu1_preregistered/visa_sample_size_error.png)
- [VisA test-FPR plot](../artifacts/sample_size_nogpu1_preregistered/visa_sample_size_test_fpr.png)
