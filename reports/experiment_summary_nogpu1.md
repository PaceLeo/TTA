# First-pass WinCLIP experiment results

Run completed on 2026-11-25 using ViT-B/16, WinCLIP temperature 0.07, image size 224, and 2x2/3x3 local windows. All rerun inference used physical GPUs 2 or 3. Physical GPU 1 was excluded.

## Cache and prior provenance

- MVTec AD was recached on physical GPU 2. The cache contains all 5,354 indexed images across 15 categories.
- VisA was cached on physical GPU 2. The cache contains all 10,821 images in the official `1cls.csv` split across 12 categories.
- The ImageNet prior uses all 50,000 images from the 14 validation Parquet shards. Its 512-dimensional normalized image-feature mean and population covariance were computed on physical GPU 3.
- The refreshed MVTec cache was compared with the earlier cache shard by shard. Image order matched and the maximum absolute difference was exactly zero for global features, patch features, global logits, patch logits, and max-pooled image logits.
- Stage 1 was calculated on CPU. Stage 2 prompt embeddings and scores were calculated on physical GPU 3.
- Machine-readable execution mapping is in [gpu1_exclusion_reruns.json](../artifacts/gpu1_exclusion_reruns.json).

## Stage 1: category-wise false positives and prior decomposition

For each held-out category, the threshold was selected from the other categories' normal training images to make their macro FPR approximately 5%. The held-out FPR was measured on the held-out category's normal training scores. The q95/q99 values also use training-normal scores. Test AUROC is a separate frozen-model metric.

| Dataset | Categories | Global LOCO FPR range | Max-pooled LOCO FPR range | Global FPR after prior centering | q99 LOCO R² |
|---|---:|---:|---:|---:|---:|
| MVTec AD | 15 | 0%–93.2% | 0%–44.2% | 0%–99.5% | -0.556 |
| VisA | 12 | 0%–84.0% | 0%–85.0% | 0%–94.6% | -0.844 |

The largest global-score FPR occurred for MVTec `metal_nut` at 93.18% and VisA `macaroni2` at 84.0%. These ranges establish a large category-wise false-positive disparity. The max-pooled image score also has substantial disparity.

The mean decomposition identity was numerically exact, with maximum absolute reconstruction errors of 2.0e-9 logit for MVTec and 2.6e-9 for VisA. The prior component variance was 27.4% of observed cross-category mean-logit variance on MVTec and 19.5% on VisA. Directly using the prior mean term to predict observed category means gave R²=-0.881 and R²=0.091, respectively. The prior mean component correlated with observed category means at Spearman rho=-0.025 for MVTec and 0.231 for VisA.

All six prior-feature versus q95/q99 Spearman confidence intervals included zero on each dataset. The q99 prediction using the prior mean, text-direction norm, and prior scale also had negative leave-one-category-out R² on both datasets. Subtracting the prior mean term increased the worst global FPR by 6.36 percentage points on MVTec and 10.56 points on VisA.

Files are [Stage 1 summary](../artifacts/stage1_nogpu1/stage1_summary.json), [MVTec category table](../artifacts/stage1_nogpu1/mvtec_per_category.csv), [VisA category table](../artifacts/stage1_nogpu1/visa_per_category.csv), [MVTec LOCO FPR figure](../artifacts/stage1_nogpu1/mvtec_loco_fpr.png), and [VisA LOCO FPR figure](../artifacts/stage1_nogpu1/visa_loco_fpr.png).

![MVTec leave-one-category-out FPR](../artifacts/stage1_nogpu1/mvtec_loco_fpr.png)

## Stage 2: fixed-image prompt interventions

The same training-normal images were rescored after changing the prompt noun. The analysis includes the correct noun, `object`, a misspelling, a fixed random string, hypernyms, available synonyms, and other dataset-category names. q95/q99 movements use paired image-level bootstrap intervals. Prediction-fit intervals use a cluster bootstrap that resamples categories, preserving the within-category prompt comparisons.

| Dataset | Non-baseline comparisons | Observed mean absolute q99 shift | Pearson r (category-cluster 95% CI) | Spearman rho (category-cluster 95% CI) | Predicted-vs-zero MSE difference (95% CI) |
|---|---:|---:|---:|---:|---:|
| MVTec AD | 287 | 0.050 logit | 0.690 [0.597, 0.780] | 0.710 [0.620, 0.787] | -0.00065 [-0.00294, 0.00146] |
| VisA | 199 | 0.042 logit | 0.675 [0.548, 0.792] | 0.660 [0.534, 0.766] | -0.00086 [-0.00188, 0.00018] |

Both fitted slopes were about 0.61, with cluster-bootstrap intervals of 0.429–0.825 on MVTec and 0.477–0.814 on VisA. The pooled relationship is positive, while predicted magnitudes are compressed relative to the identity line. The prediction-minus-zero MSE interval includes zero for both datasets, so the analysis does not establish a predictive-error improvement over assuming no movement.

The `object` prompt reduced held-out FPR variance from 0.0535 to 0.0381 on MVTec and from 0.0539 to 0.0477 on VisA. The worst class FPR fell from 93.2% to 78.2% on MVTec and from 84.0% to 79.1% on VisA. Cross-category q99 spread increased from 0.0833 to 0.0974 on MVTec, and decreased from 0.1137 to 0.0997 on VisA. The effect is therefore mixed across datasets.

Files are [Stage 2 summary](../artifacts/stage2_nogpu1/stage2_summary.json), [MVTec prompt shifts](../artifacts/stage2_nogpu1/mvtec_prompt_shifts.csv), [VisA prompt shifts](../artifacts/stage2_nogpu1/visa_prompt_shifts.csv), [MVTec predicted-vs-observed figure](../artifacts/stage2_nogpu1/mvtec_prompt_shift.png), and [VisA predicted-vs-observed figure](../artifacts/stage2_nogpu1/visa_prompt_shift.png).

![MVTec predicted versus observed prompt movement](../artifacts/stage2_nogpu1/mvtec_prompt_shift.png)

## Alternative branch: normal sample size

Because prior-based q99 prediction and prior centering did not pass the planned method gate, the next analysis measures q95/q99 estimation error when only a subset of training normals is available. For each category, 1,000 without-replacement subsamples estimate each quantile. The reference is the empirical quantile from all training normals. Each threshold is also evaluated on independent test-normal images.

At a sample size of 50, all 15 MVTec categories are represented. For the global score, median absolute q99 estimation error is 0.339 category standard deviations and the aggregate 90th-percentile class error is 1.04 standard deviations. At 200 samples, the median error falls to 0.054 SD, though only 14 categories are represented because `toothbrush` has 60 training normals. For VisA, all 12 categories are represented at 400 samples, where median q99 error is 0.052 SD and aggregate 90th-percentile class error is 0.317 SD. At 200 VisA samples, median q99 error is 0.150 SD.

The MVTec N=200 global q95 result required a dedicated audit. Train and test use identical preprocessing, no test scores tie the train q95 threshold, and N=200 subset thresholds give the same per-class test exceedance counts as full train/good q95 thresholds. A train-ECDF finite-sample null predicts 5.09% macro FPR, versus the observed 10.05%. The detailed class-level KS tests, exchangeability permutations, and industrial-mean LOCO comparison are in [`reports/targeted_followup_nogpu1.md`](targeted_followup_nogpu1.md).

Files are [sample-size summary](../artifacts/sample_size_nogpu1/sample_size_summary.json), [MVTec sample-size table](../artifacts/sample_size_nogpu1/mvtec_sample_size.csv), [VisA sample-size table](../artifacts/sample_size_nogpu1/visa_sample_size.csv), [MVTec quantile-error figure](../artifacts/sample_size_nogpu1/mvtec_sample_size_error.png), and [VisA independent test-FPR figure](../artifacts/sample_size_nogpu1/visa_sample_size_test_fpr.png).

## Decision

The category-wise false-positive disparity is established. Prompt changes causally move scores on fixed images, and the generic-prior predictions have a moderate pooled association with those movements. However, the prior-based q99 cross-validation models have negative R², direct prior centering worsens the worst-class FPR, and the cluster-bootstrap error comparison does not establish lower prediction error than the zero-shift baseline. The evidence does not support proceeding to tune a prior-based calibration method under the original decision rule. The sample-size study provides a concrete alternative analysis, with results that vary by dataset and score aggregation.

## Follow-up: audit of MVTec's N=200 q95 test FPR

The audit checks cached preprocessing, fresh image feature recomputation, the quantile implementation, tie handling, the category score distributions, and a finite-sample reference simulation.

| Check | MVTec AD | VisA |
|---|---:|---:|
| Cached transform equals audit transform | Yes | Yes |
| Repeated transform deterministic | Yes | Yes |
| Fresh global feature recomputations | 60 | 48 |
| Maximum absolute feature difference | 4.99e-7 | 6.41e-7 |
| Test ties at training q95 under `>` vs. `>=` | 0 | 0 |
| Global-score categories with KS shift after within-dataset BH correction | 3/15 | 0/12 |
| Global-score categories with q95 test-FPR excess after exact-binomial BH correction | 2/15 | 0/12 |

Both splits use the same OpenCLIP preprocessing: bicubic resize to 224, center crop, RGB conversion, tensor conversion, and CLIP normalization. The training and test indexers each apply the same encoder transform. A fresh image encoding reproduced the cached global features to below 6.5e-7. Both threshold paths use NumPy's default linear `quantile`, and the FPR comparison uses strict `test_score > threshold`. No cached test normal equaled a global q95 or q99 threshold, so changing strict `>` to `>=` would not change these results.

For global scores, the classes with FDR-adjusted KS results below 0.05 are MVTec `bottle` (D=0.456, adjusted p=0.0042), `carpet` (D=0.393, adjusted p=0.0042), and `leather` (D=0.312, adjusted p=0.0294). The positive test-minus-train mean differences and Cohen's d are 0.0231 / 1.07, 0.0080 / 0.70, and 0.0092 / 0.57 logit / SD. The mean shift is not a simple uniform offset across all categories. VisA has no global-score category passing the KS false-discovery correction.

At the full train/good q95 threshold, the MVTec global test-normal FPR is 25.0% for bottle (5/20) and 21.4% for carpet (6/28). A one-sided nominal-5% binomial screen with BH correction across the 15 classes gives adjusted p=0.0193 for both. This screen is diagnostic because the train q95 itself is estimated. Their Wilson intervals are wide, at 11.2%–46.9% and 10.2%–39.5%, reflecting the small test-normal counts. Leather's q95 test FPR is 9.4%, with a wide interval and an adjusted nominal-binomial p of 0.458. Eight of the 14 MVTec classes with at least 200 training normals have q95 test FPR above 8%. VisA's median global q95 test FPR is exactly 5.0%, and no class shows FDR-significant KS or nominal-binomial q95 excess evidence.

The finite-sample reference treats each category's empirical train/good score distribution as the population, repeatedly draws 200 calibration images without replacement, and calculates the expected exceedance rate of each resulting q95 threshold against the training empirical CDF. For the 14 MVTec classes with at least 200 train normals, this null gives a macro mean FPR of 5.09% and a macro median FPR of 4.95%. The actual test-normal FPR from the N=200 thresholds' category medians is 10.05%. Applying the full available training q95 thresholds gives the same 10.05% macro FPR for those 14 classes. The median signed N=200 threshold error across classes is only 0.0012 training-score standard deviations. The extra five percentage points therefore persist with full train/good q95 thresholds and are not explained by q95 subsampling bias.

The result supports train/test normal-score nonstationarity in the evaluated MVTec split, especially for bottle and carpet. It is not equally strong across every MVTec class and is not detected in VisA global scores. The small MVTec test-normal counts limit per-category FPR precision, so confidence intervals should accompany the point estimates.

Per-category global-score results are listed below. KS p-values are BH-adjusted within each dataset. Test FPR intervals are Wilson 95% intervals.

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

Files are [normal-shift summary](../artifacts/normal_split_audit_nogpu1/normal_shift_summary.json), [per-category KS, mean, and FPR table](../artifacts/normal_split_audit_nogpu1/normal_shift_by_category.csv), [N=200 empirical-null simulation](../artifacts/normal_split_audit_nogpu1/finite_sample_q95_null_by_category.csv), and [N=200 threshold versus full-train-q95 table](../artifacts/normal_split_audit_nogpu1/mvtec_q95_n200_vs_full_train.csv).

![MVTec test FPR at full train q95](../artifacts/normal_split_audit_nogpu1/mvtec_normal_test_fpr.png)

## Follow-up: replace ImageNet mean with industrial means

The alternative centering mean is the equal-category average of L2-normalized global features from train/good images. In a within-dataset LOCO fold, the held-out category contributes no images to the mean. The cross-dataset VisA-to-MVTec mean uses all VisA categories' train/good features, while each MVTec evaluation category remains held out from its threshold fit.

| Target / score | Raw worst-category FPR | ImageNet mean centering | Other-class industrial mean | Cross-dataset source mean |
|---|---:|---:|---:|---:|
| MVTec global | 93.2% | 99.5% | 99.5% | VisA → MVTec 100.0% |
| VisA global | 84.0% | 94.6% | 94.0% | MVTec → VisA 98.8% |
| MVTec max-pool | 44.2% | 78.6% | 94.1% | VisA → MVTec 99.5% |
| VisA max-pool | 85.0% | 75.7% | 80.2% | MVTec → VisA 96.2% |

For global scores, same-dataset industrial means increase the worst FPR by 6.36 percentage points for MVTec and 10.0 points for VisA. VisA's source mean on MVTec increases it by 6.82 points. This removes the ImageNet-domain objection without improving the global-score result. Max-pool results are mixed, with VisA's same-dataset industrial mean lowering the worst FPR by 4.78 points while MVTec's raises it by 49.9 points.

The per-fold thresholds and all target category FPRs are in [industrial-prior LOCO results](../artifacts/industrial_prior_nogpu1/industrial_prior_loco_fpr.csv); [summary table](../artifacts/industrial_prior_nogpu1/centering_comparison.csv) compares raw, ImageNet, within-dataset industrial, and cross-dataset means.
