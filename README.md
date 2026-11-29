# WinCLIP score-calibration experiments

This project provides the cache and analysis pipeline for testing whether WinCLIP's
normal-score upper tails vary by category, whether CLIP text directions predict that
variation, and how fixed-image prompt substitutions move the tails.

The primary Stage 1 datasets are MVTec AD and VisA. Real-IAD is supported by the
index validator and can be cached for later external analysis. Its train/test protocol
is kept separate from the primary two-dataset study.

## Environment and files

The repository expects the uv environment and the local OpenAI CLIP ViT-B/16 checkpoint
already prepared by the project owner. The default checkpoint is
`weights/clip/ViT-B-16.pt`. Dataset roots are expected at `dataset/mvtec`, `dataset/visa`,
and `dataset/realiad`. The prior command requires ImageNet validation Parquet shards in
`dataset/imagenet-1k/data` with names matching `validation-*.parquet`.

Physical GPU 1 is excluded by the inference entry points. Set `CUDA_VISIBLE_DEVICES` to a
numeric physical ID of 0, 2, or 3 before every GPU command. For example, use
`CUDA_VISIBLE_DEVICES=2` for one job and `CUDA_VISIBLE_DEVICES=3` for an independent job.
The cache and prior metadata save the selected physical device, and analysis refuses inputs
with missing GPU provenance or provenance from physical GPU 1.

Install the project dependencies and show the available commands with:

```bash
uv sync
uv run cnsr-net-post --help
```

Check the official dataset indices before inference:

```bash
uv run cnsr-net-post validate-data
```

VisA uses the supplied `split_csv/1cls.csv`. MVTec uses only `train/good` as training
normal images and the official test folders for test data. Real-IAD uses its per-category
JSON file and `OK` class as normal.

## Stage 0: feature and score cache

Start with a GPU smoke run in a disposable output directory. It caches a few images from
each class and split without touching any existing full run:

```bash
uv run cnsr-net-post cache \
  --datasets mvtec visa \
  --limit 2 \
  --batch-size 2 \
  --output /tmp/winclip-smoke
```

Run the full cache after checking the smoke output:

```bash
uv run cnsr-net-post cache \
  --datasets mvtec visa \
  --batch-size 8 \
  --output artifacts/score_cache/winclip_vit_b16
```

The cache is split by dataset, train/test split, category, and shard. It stores normalized
global and projected patch-token features, each scale's window features, raw global/patch/
window logits before sigmoid, derived image scores and patch maps, labels, image paths,
prompt texts, individual prompt embeddings, pooled `t_normal`/`t_anomaly`, and `delta_text`.
Each cache run records the checkpoint hash, OpenCLIP version, image size, scales, temperature,
and pooling definitions. Existing cache directories are protected from accidental
overwriting. `--resume` skips complete shards in a matching run.

The scoring temperature is fixed at 0.07, matching the vendored WinCLIP implementation.
The raw logit is the normalized image/window/patch feature dotted with the normalized
anomaly-minus-normal text prototype, divided by 0.07. Image-level max pooling is stored
separately as `max(global logit, all patch-token logits, all 2x2 and 3x3 window logits)`.
The patch probability map follows WinCLIP's harmonic aggregation of sigmoid window scores
per scale and across the global and local scales. These two outputs let Stage 1 compare
global-only and max-pooled image scores.

The vendored WinCLIP inference returns the global score for image-level classification.
The max-pooled score is a separate study score, retained to test the pooling effect in the
experiment plan. Report the two score definitions separately.

The cache command loads the local TorchScript checkpoint into the OpenCLIP `ViT-B-16`
architecture. It verifies all learned tensor keys match and ignores only TorchScript
metadata keys. It does not download pretrained model weights.

## ImageNet generic prior

Compute the normalized global image-feature mean and population covariance from the
ImageNet validation split:

```bash
uv run cnsr-net-post imagenet-prior \
  --data-dir dataset/imagenet-1k/data \
  --output artifacts/priors/imagenet_vit_b16.npz
```

The prepared ImageNet mount now contains all 14 validation Parquet shards. The complete
50,000-image validation split is used for the prior. `--max-images` is provided for pipeline
smoke checks only. Prior files record the split, sample count, checkpoint hash, and physical
GPU used, and partial smoke priors cannot be used for final analysis.

## Stage 1: existence, decomposition, and correlations

Run the first FPR decision point before the ImageNet prior is available:

```bash
uv run cnsr-net-post analyze \
  --fpr-only \
  --cache artifacts/score_cache/winclip_vit_b16 \
  --datasets mvtec visa \
  --bootstrap 1000 \
  --output artifacts/stage1_fpr
```

This produces the category FPR table, q95/q99 estimates and bootstrap intervals, secondary
test AUROC, and global-versus-maxpool plot. It uses held-out category training normals only
for FPR evaluation. The ImageNet prior is needed for the mean decomposition, prior
correlations, q99 cross-validation model, and prior-centering comparison.

After the ImageNet validation prior is available, run the full leave-one-category-out
analysis:

```bash
uv run cnsr-net-post analyze \
  --cache artifacts/score_cache/winclip_vit_b16_confirmed \
  --prior artifacts/priors/imagenet_vit_b16_nogpu1.npz \
  --datasets mvtec visa \
  --bootstrap 1000 \
  --output artifacts/stage1_nogpu1
```

For each held-out category, one common threshold is fit on the remaining categories' normal
training images to make their macro-average FPR as close as possible to 5%. The held-out
category's FPR is then measured on its normal training images. Results are reported for
global-only and max-pooled image logits. The output includes per-category q95/q99 and
bootstrap intervals, test AUROC as a frozen-model secondary metric, LOCO FPR plots, the
global-mean logit decomposition, correlations with the prior mean/norm/scale, and a LOCO
q99 prediction score.

The global mean identity is evaluated from cached normalized image features and the exact
text direction. The Gaussian prior q95/q99 values are diagnostic approximations based on
the ImageNet covariance. They are not substituted for the observed category-specific
quantiles. The confidence intervals bootstrap images for each category's quantile and
bootstrap categories for the cross-category Spearman correlations.

## Stage 2: fixed-image prompt intervention

Review the substitutions in `configs/prompt_variants.yaml` before inspecting the outputs.
Each category's same normal images are rescored using the same prompt ensemble and a
replacement object noun. The configured controls include the correct category noun,
`object`, every other category noun, a deterministic misspelling, a fixed random string,
and the listed lexical substitutions.

Run observed prompt shifts and their paired intervals before the generic prior is ready:

```bash
uv run cnsr-net-post intervene \
  --cache artifacts/score_cache/winclip_vit_b16 \
  --datasets mvtec visa \
  --variants configs/prompt_variants.yaml \
  --bootstrap 200 \
  --output artifacts/stage2_observed
```

Add `--prior artifacts/priors/imagenet_vit_b16.npz` after computing the full validation
prior to also produce the predicted-versus-observed q99 scatter and prior-based movement.

```bash
uv run cnsr-net-post intervene \
  --cache artifacts/score_cache/winclip_vit_b16_confirmed \
  --prior artifacts/priors/imagenet_vit_b16_nogpu1.npz \
  --datasets mvtec visa \
  --variants configs/prompt_variants.yaml \
  --bootstrap 200 \
  --fit-bootstrap 2000 \
  --output artifacts/stage2_nogpu1
```

The paired-image output records observed global mean, q95 and q99 movement with paired
bootstrap intervals, plus the observed max-pooled q99. It compares cross-category q99
spread and LOCO FPR variance for the `object` control with the correct-name prompts. When a
prior is supplied, it also stores each prompt template's embeddings and adds prior-predicted
q95/q99 movement. The `object` prompt uses WinCLIP's prompt ensemble with an object-neutral
noun. It is not an AnomalyCLIP model result.

## Alternative branch: normal sample-size study

The q99 prediction and prior-centering gates did not pass on MVTec AD and VisA. The planned
alternative is to quantify normal-image requirements for stable class-specific q95/q99
thresholds. This command repeatedly subsamples training-normal scores without replacement,
compares each estimate with the full training-normal quantile, and evaluates the estimated
threshold on the independent test-normal images:

```bash
CUDA_VISIBLE_DEVICES='' uv run cnsr-net-post sample-size \
  --cache artifacts/score_cache/winclip_vit_b16_sample_size_input \
  --datasets mvtec visa \
  --bootstrap 1000 \
  --output artifacts/sample_size_nogpu1_preregistered
```

Before this analysis, the threshold-error tolerance is fixed at 0.25 category training-score
standard deviations, using the 90th percentile of absolute subsample errors. The acceptable
independent test-normal FPR ranges are 3%–8% for q95 and 0%–2% for q99. A category's required
calibration count is the smallest tested size meeting the error criterion. Its test FPR is
reported separately with a 95% Wilson interval enveloped over calibration-subset thresholds.
The report marks interval-based transfer only when the full interval lies inside the applicable
FPR range.

The analysis reports q95/q99 and global/max-pooled scores separately. Categories with fewer
train normals than a requested common sample size are omitted from that point and shown in the
coverage count. Each class's full training-normal count is also evaluated as a reference row.
Machine-readable category-by-size results, flat sample-size summaries, and class-specific
required counts are saved with the summary and plots. The full-training quantile is an
empirical stability reference, not an unknown population quantile.

The final run, class-specific results, test-FPR intervals, and plots are in
[`reports/sample_size_nogpu1_preregistered.md`](reports/sample_size_nogpu1_preregistered.md).

## Completed first-pass results

The complete results and per-category tables are in
`reports/experiment_summary_nogpu1.md`. Leave-one-category-out global FPR ranged from 0% to
93.2% on MVTec AD and 0% to 84.0% on VisA. Adding the ImageNet prior mean as a category
offset increased the worst FPR to 99.5% and 94.6%. The exact global-mean decomposition
reconstructed observed means to less than 3e-9 logit, while the q99 leave-one-category-out
prediction had negative R² on both datasets.

Fixed-image prompt substitutions moved q99 and had a positive category-cluster-bootstrap
association with prior-predicted movement. The fitted slopes were about 0.61 for both
datasets, below the identity line. The cluster-bootstrap error comparison did not establish
that the prior prediction improves squared error over a zero-shift baseline. The object-only
prompt reduced FPR variance on both datasets, while its q99-spread effect differed by dataset.

The targeted review of MVTec's 10.1% N=200 test-FPR result and the source-domain industrial
mean comparison are documented in [`reports/targeted_followup_nogpu1.md`](reports/targeted_followup_nogpu1.md).
The transform and cached-feature audit found no split-specific preprocessing or threshold
comparison implementation difference. Replacing the ImageNet mean with an industrial-domain
mean did not improve the worst global-score FPR.

Reproduce the score-shift audit and source-mean LOCO comparison with:

```bash
CUDA_VISIBLE_DEVICES=3 uv run cnsr-net-post audit-normal-shift \
  --cache artifacts/score_cache/winclip_vit_b16_confirmed \
  --data-root dataset \
  --datasets mvtec visa \
  --device cuda \
  --calibration-sample-size 200 \
  --null-replicates 5000 \
  --exchangeability-replicates 10000 \
  --output artifacts/normal_split_audit_nogpu1

uv run cnsr-net-post industrial-prior \
  --cache artifacts/score_cache/winclip_vit_b16_confirmed \
  --imagenet-stage1 artifacts/stage1_nogpu1/stage1_summary.json \
  --datasets mvtec visa \
  --output artifacts/industrial_prior_nogpu1
```

## Method and interpretation notes

- Stage 1 was run on ViT-B/16 first. A second backbone should be added only after the first
  pipeline and decision point pass, using its own local checkpoint, cache, and ImageNet
  prior.
- Use only normal training images for q95/q99, threshold fit, and prompt shifts. Test
  images are retained for the separately reported frozen-model detection metric.
- Category-level q99 is noisy for small classes. Read the bootstrap interval with the point
  estimate and do not interpret a small apparent difference as stable evidence.
- The primary check is whether the held-out normal FPR range is materially wider than the
  planned 3%–8% reference band. This effect was present. The q99 prediction and prior-centering
  checks were weak, so the current follow-up is the normal sample-size study rather than
  tuning a prior-based calibration method.
- Physical GPU 1 is excluded from experiment runs. The final rerun records the physical GPU
  for each cache, prior, and prompt-intervention summary.
- All dataset indexing and analysis commands run without model inference. Full cache,
  ImageNet prior, and prompt intervention commands require the configured `uv` environment,
  a visible CUDA device for practical runtime, and the local checkpoint.
