# Targeted follow-up: MVTec q95 audit and industrial-mean centering

All audit encodings ran on physical GPU 3. Score-distribution, permutation, and LOCO-statistic calculations used cached features on CPU. GPU 1 was not used.

## 1. Engineering audit

The train/good and test/good image records go through the same image encoder and the same preprocessing object. Cache metadata and the rerun transform representation match exactly. Both use OpenCLIP's bicubic resize to 224 pixels, center crop to 224×224, RGB conversion, tensor conversion, and CLIP normalization.

The audit freshly transformed and re-encoded 60 MVTec and 48 VisA normal images selected from both splits. Repeated transforms were deterministic. The largest absolute difference between a fresh global feature and its cached feature was 4.99e-7 for MVTec and 6.41e-7 for VisA. Train and test are indexed separately, but their image scoring path is shared.

Both q95 calculations use NumPy's default linear quantile. FPR is counted with the strict comparison `score > threshold`. No test normal equaled the training q95 threshold in any category, so changing the comparison to `>=` would not change the audited rates.

## 2. What produces the MVTec 10.1% result

The N=200 figure is the macro mean of each eligible category's median test FPR over repeated calibration subsets. It covers the 14 MVTec categories with at least 200 training normals. `toothbrush`, with 60 train/good images, is omitted from this N=200 row.

| MVTec global q95 evaluation | Macro test FPR |
|---|---:|
| Nominal quantile target | 5.00% |
| N=200 train-normal subset threshold | 10.05% |
| Full train/good q95 threshold, same 14 categories | 10.05% |
| Full train/good q95 threshold, all 15 categories | 9.38% |
| N=200 threshold under train-ECDF finite-sample null | 5.09% expected, 4.95% median |

Across the 14 eligible classes, the median signed error of the N=200 median threshold relative to the full train q95 is 0.0012 training-score standard deviations. The median per-category median absolute threshold error over the subsample repetitions is 0.031 SD. Most importantly, for every eligible category the observed test-FPR count was identical at the N=200 median threshold and the full train q95 threshold. The 10.05% macro value is already present when using the full train/good q95. Finite-sample threshold estimation contributes effectively zero to the observed macro FPR difference in this run.

The finite-sample null repeatedly selects 200 images without replacement from each category's train/good scores. It then measures exceedance probability against the train empirical CDF. The null produces an expected macro FPR of 5.09%, close to the nominal 5%, while the observed test/good FPR remains 10.05%. This isolates train/test score nonstationarity from finite-sample q95 variability.

## 3. Which classes show train/test normal-score differences

For every class, the table reports global-logit differences, Cohen's d, a two-sample KS test, FDR-adjusted KS p-values within the dataset, and the independent test-normal FPR at the full train/good q95 threshold. Wilson intervals show uncertainty from the finite test-normal count.

### MVTec AD

| Category | Train/test normals | Test−train mean logit | Cohen's d | KS D | KS adjusted p | Test FPR at train q95 |
|---|---:|---:|---:|---:|---:|---:|
| bottle | 209/20 | +0.0231 | +1.07 | 0.456 | 0.0042 | 25.0% (11.2%–46.9%) |
| cable | 224/58 | -0.0055 | -0.12 | 0.114 | 0.8097 | 1.7% (0.3%–9.1%) |
| capsule | 219/23 | +0.0055 | +0.22 | 0.140 | 0.8336 | 8.7% (2.4%–26.8%) |
| carpet | 280/28 | +0.0080 | +0.70 | 0.393 | 0.0042 | 21.4% (10.2%–39.5%) |
| grid | 264/21 | -0.0033 | -0.14 | 0.159 | 0.8336 | 4.8% (0.8%–22.7%) |
| hazelnut | 391/40 | +0.0158 | +0.35 | 0.223 | 0.1696 | 5.0% (1.4%–16.5%) |
| leather | 245/32 | +0.0092 | +0.57 | 0.312 | 0.0294 | 9.4% (3.2%–24.2%) |
| metal_nut | 220/22 | +0.0046 | +0.20 | 0.236 | 0.4026 | 4.5% (0.8%–21.8%) |
| pill | 267/26 | +0.0051 | +0.14 | 0.132 | 0.8336 | 11.5% (4.0%–29.0%) |
| screw | 320/41 | +0.0037 | +0.20 | 0.138 | 0.7444 | 7.3% (2.5%–19.4%) |
| tile | 230/33 | -0.0003 | -0.01 | 0.107 | 0.8556 | 3.0% (0.5%–15.3%) |
| toothbrush | 60/12 | +0.0056 | +0.24 | 0.200 | 0.8336 | 0.0% (0.0%–24.2%) |
| transistor | 213/60 | +0.0106 | +0.42 | 0.188 | 0.1916 | 10.0% (4.7%–20.1%) |
| wood | 247/19 | +0.0070 | +0.27 | 0.223 | 0.5747 | 15.8% (5.5%–37.6%) |
| zipper | 240/32 | +0.0105 | +0.41 | 0.215 | 0.3235 | 12.5% (5.0%–28.1%) |

Bottle, carpet, and leather pass the two-sided KS test after Benjamini–Hochberg correction. Bottle and carpet also have the strongest upper-tail false-positive evidence. For the full train q95 threshold, bottle has 5 test false positives among 20 normal images, and carpet has 6 among 28.

An additional train/test exchangeability permutation test pools each class's train and test normal logits, shuffles the split labels while preserving split sizes, and recomputes the q95 threshold in each permutation. At 10,000 permutations, bottle's upper-tail p-value is 0.0049 and carpet's is 0.0048. After FDR correction across 15 classes, both are 0.0367. The permutation null's 97.5th percentile test FPR is 15.0% for bottle and 14.3% for carpet, below their observed 25.0% and 21.4%.

### VisA

| Category | Train/test normals | Test−train mean logit | Cohen's d | KS D | KS adjusted p | Test FPR at train q95 |
|---|---:|---:|---:|---:|---:|---:|
| candle | 900/100 | -0.0028 | -0.12 | 0.114 | 0.5851 | 7.0% (3.4%–13.7%) |
| capsules | 542/60 | -0.0029 | -0.17 | 0.126 | 0.7361 | 3.3% (0.9%–11.4%) |
| cashew | 450/50 | +0.0023 | +0.09 | 0.111 | 0.8056 | 2.0% (0.4%–10.5%) |
| chewinggum | 453/50 | +0.0014 | +0.08 | 0.096 | 0.9194 | 2.0% (0.4%–10.5%) |
| fryum | 450/50 | -0.0003 | -0.01 | 0.087 | 0.9442 | 4.0% (1.1%–13.5%) |
| macaroni1 | 900/100 | +0.0030 | +0.11 | 0.112 | 0.5851 | 8.0% (4.1%–15.0%) |
| macaroni2 | 900/100 | +0.0220 | +0.28 | 0.151 | 0.3600 | 8.0% (4.1%–15.0%) |
| pcb1 | 904/100 | -0.0003 | -0.01 | 0.047 | 0.9811 | 6.0% (2.8%–12.5%) |
| pcb2 | 901/100 | +0.0014 | +0.07 | 0.116 | 0.5851 | 3.0% (1.0%–8.5%) |
| pcb3 | 905/101 | -0.0020 | -0.06 | 0.084 | 0.7621 | 7.9% (4.1%–14.9%) |
| pcb4 | 904/101 | -0.0021 | -0.08 | 0.094 | 0.7361 | 4.0% (1.6%–9.7%) |
| pipe_fryum | 450/50 | +0.0016 | +0.05 | 0.120 | 0.7621 | 6.0% (2.1%–16.2%) |

No VisA category passes the KS FDR correction or the exchangeability permutation FDR test at q95. The q95 macro mean test FPR is 5.10% using full training quantiles and 5.35% using the median FPR over N=200 calibration subsets.

These results support category-specific normal train/test score shift in MVTec, with strongest evidence for bottle and carpet. They do not support a uniform shift across all MVTec categories or the same global-score finding for VisA. The low MVTec test-normal counts produce wide FPR intervals and make class-level estimates coarse.

Audit outputs are [normal-shift summary](../artifacts/normal_split_audit_nogpu1/normal_shift_summary.json), [per-category distribution and FPR table](../artifacts/normal_split_audit_nogpu1/normal_shift_by_category.csv), [finite-sample q95 null table](../artifacts/normal_split_audit_nogpu1/finite_sample_q95_null_by_category.csv), and [N=200 versus full-train-q95 table](../artifacts/normal_split_audit_nogpu1/mvtec_q95_n200_vs_full_train.csv).

## 3. Industrial source-domain mean centering

For each target LOCO fold, the within-dataset prior is the equal-category mean of global train/good image features from the other industrial categories. The held-out category contributes no images to its prior. Cross-dataset rows use the complete source dataset mean. The prior induces a category-specific logit offset through the same CLIP text direction, after which the LOCO threshold is reselected on the remaining target categories.

| Target dataset / score | Raw worst FPR | ImageNet mean | Other-class industrial mean | Other-dataset mean |
|---|---:|---:|---:|---:|
| MVTec global | 93.2% | 99.5% | 99.5% | VisA → MVTec 100.0% |
| VisA global | 84.0% | 94.6% | 94.0% | MVTec → VisA 98.8% |
| MVTec max-pool | 44.2% | 78.6% | 94.1% | VisA → MVTec 99.5% |
| VisA max-pool | 85.0% | 75.7% | 80.2% | MVTec → VisA 96.2% |

The global-score result does not improve when the ImageNet prior is replaced by an industrial-domain mean. The within-dataset industrial mean increases the worst global FPR by 6.36 points on MVTec and 10.0 points on VisA. Using VisA as the MVTec source mean increases the worst FPR by 6.82 points. Max-pool results remain mixed, with VisA same-domain centering reducing its worst FPR by 4.78 points while MVTec same-domain centering increases it by 49.9 points.

The full [industrial centering comparison](../artifacts/industrial_prior_nogpu1/centering_comparison.csv) includes macro FPR, category-wise variance, and all LOCO worst-class changes. Fold-level thresholds and predictions are in [industrial_prior_loco_fpr.csv](../artifacts/industrial_prior_nogpu1/industrial_prior_loco_fpr.csv).

## Conclusion for these checks

There is no preprocessing, interpolation, quantile-method, or strict/inclusive tie bug behind the 10.1% result. The N=200 empirical threshold variation is small and gives the same test classification count as the full train q95 threshold in each eligible MVTec class. A train-ECDF finite-sample null predicts about 5.1%, while the independent test normals produce 10.05%. The strongest nonstationarity evidence is class-specific to MVTec bottle and carpet, and the industrial-mean row does not rescue global-score centering.
