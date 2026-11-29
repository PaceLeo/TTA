# Sample-size and threshold-transfer protocol

The error tolerance and test-FPR ranges below were fixed before sample-size analysis. A
preliminary run used the same decision criteria, then the common sample-size grid was expanded
to resolve nearby thresholds and class availability boundaries. The final run uses existing
full ViT-B/16 score caches and does not run model inference.

## Decision criteria

- The nominal false-positive targets are 5% for q95 and 1% for q99.
- The acceptable independent test-normal FPR range is 3%–8% for q95 and 0%–2% for q99.
- Threshold error is the absolute difference between a subsample quantile and the empirical
  quantile from all available training normals, divided by that category and score's full
  training-normal sample standard deviation.
- A category meets the threshold-error criterion at a sample size when the 90th percentile
  of its repeated subsample absolute errors is at most 0.25 training-score standard deviations.
  Its required calibration count is the smallest tested sub-full sample size meeting this
  criterion. If none does, its full training-normal count is reported as a reference-only
  result. This does not establish a passing sub-full calibration size.
- A category's threshold is considered to transfer robustly when its 95% interval
  for independent test-normal FPR lies entirely inside the corresponding acceptable range.
  Point-estimate range coverage is also reported separately.

## Resampling and reporting

For each requested sample size, 1,000 training-normal subsets are drawn without replacement.
Each subset supplies separate q95 and q99 estimates for global and max-pooled scores. For each
threshold, a 95% Wilson interval is calculated from its false-positive count on the independent
test-normal images. The lower and upper interval endpoints are then enveloped over the
calibration-subset draws using the 2.5th and 97.5th percentiles, respectively. This reports
finite test-normal sampling uncertainty alongside calibration-subset variation. The point
estimate is the median FPR over calibration subsets evaluated on the observed independent
test-normal set.

Each dataset, quantile, score definition, and sample size is reported separately. Tables include
the fraction of categories eligible at that sample size, category-level signed and absolute
threshold-error distributions, independent test FPR with intervals, and counts of categories
inside the FPR range by point estimate and by full-interval containment. The empirical
full-training quantile is a stability reference, not an unknown population quantile.

The sample-size grid is 5, 10, 20, 30, 50, 60, 75, 100, 125, 150, 175, 200, 215, 225, 240,
250, 260, 275, 300, 325, 350, 375, 390, 400, 450, 500, 525, 540, 550, 600, 650, 700, 750,
800, 850, and 900. These extra points resolve thresholds that had not passed by 200 and
category availability boundaries. Each category also gets one full-training-size row as an
empirical reference check. Full-training rows are excluded when counting error-criterion
passes because their error is zero by construction. The grid covers MVTec's training-normal
maximum of 391 and the VisA category with 542 training normals.
