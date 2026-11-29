# Real-IAD streaming baselines on flows A, B1, B2, and C

This run treats the four requested streams as the existing Flow A plus the three newly specified flows B1, B2, and C. It evaluates five methods on `pcb`, `button_battery`, `mint`, `zipper`, and `toothbrush`, using seeds 2026, 2027, and 2028. Each stream has 1,200 frames per category and seed.

All scores use the existing DINOv2 ViT-B/14-Reg4 patch cache with 1,369 patches × 768 dimensions, L2-normalized cosine distance, top-10 patch aggregation, nearest-rank q95 calibration, and predict-then-update evaluation. The existing feature grid is 37 × 37 rather than 32 × 32, so these results preserve the cached 1,369-patch specification.

## Mean across 15 category/seed combinations

| Flow | Method | AUROC | Normal FPR | Minimum chunk AUROC | Update ms/frame |
|---|---|---:|---:|---:|---:|
| A | Static | 0.792 ± 0.092 | 0.126 ± 0.054 | 0.675 ± 0.132 | 0.004 ± 0.000 |
| A | FramewiseIN | 0.748 ± 0.086 | 0.126 ± 0.058 | 0.616 ± 0.112 | 0.004 ± 0.000 |
| A | CausalTPA | 0.510 ± 0.036 | 0.523 ± 0.254 | 0.369 ± 0.089 | 0.213 ± 0.010 |
| A | FeatureEMA | 0.794 ± 0.094 | 0.107 ± 0.055 | 0.674 ± 0.136 | 0.389 ± 0.271 |
| A | OfflineOracle | 0.847 ± 0.074 | 0.117 ± 0.055 | 0.746 ± 0.115 | 0.004 ± 0.000 |
| B1 | Static | 0.773 ± 0.090 | 0.154 ± 0.088 | 0.656 ± 0.117 | 0.005 ± 0.000 |
| B1 | FramewiseIN | 0.725 ± 0.082 | 0.155 ± 0.092 | 0.602 ± 0.101 | 0.004 ± 0.000 |
| B1 | CausalTPA | 0.508 ± 0.038 | 0.523 ± 0.256 | 0.375 ± 0.084 | 0.237 ± 0.008 |
| B1 | FeatureEMA | 0.779 ± 0.094 | 0.122 ± 0.084 | 0.662 ± 0.130 | 0.350 ± 0.013 |
| B1 | OfflineOracle | 0.845 ± 0.077 | 0.109 ± 0.055 | 0.744 ± 0.123 | 0.005 ± 0.000 |
| B2 | Static | 0.552 ± 0.030 | 0.702 ± 0.052 | 0.388 ± 0.080 | 0.004 ± 0.000 |
| B2 | FramewiseIN | 0.526 ± 0.024 | 0.705 ± 0.036 | 0.323 ± 0.127 | 0.004 ± 0.000 |
| B2 | CausalTPA | 0.522 ± 0.029 | 0.488 ± 0.257 | 0.367 ± 0.085 | 0.215 ± 0.016 |
| B2 | FeatureEMA | 0.669 ± 0.099 | 0.417 ± 0.212 | 0.519 ± 0.142 | 0.369 ± 0.190 |
| B2 | OfflineOracle | 0.841 ± 0.090 | 0.089 ± 0.067 | 0.756 ± 0.127 | 0.004 ± 0.000 |
| C | Static | 0.764 ± 0.116 | 0.152 ± 0.087 | 0.658 ± 0.118 | 0.004 ± 0.000 |
| C | FramewiseIN | 0.706 ± 0.120 | 0.154 ± 0.092 | 0.588 ± 0.096 | 0.004 ± 0.000 |
| C | CausalTPA | 0.544 ± 0.171 | 0.518 ± 0.256 | 0.341 ± 0.107 | 0.232 ± 0.011 |
| C | FeatureEMA | 0.769 ± 0.118 | 0.122 ± 0.084 | 0.667 ± 0.129 | 0.441 ± 0.399 |
| C | OfflineOracle | 0.831 ± 0.125 | 0.109 ± 0.047 | 0.719 ± 0.139 | 0.004 ± 0.000 |

## Flow construction and event diagnostics

- **B1** reuses the exact A frame order. Frames 0–199 are byte-identical to A. The darkening factor progresses from 1.0 at frame 200 to 0.7 at frame 599, then switches to 1.25 at frame 600. Brightening uses a bounded shoulder curve, keeping already-white pixels from creating additional white clipping. Mean step recovery is reported below in frames after frame 600.
- **B2** uses three 400-frame view batches, C1/C2, C3/C4, then C5. Each batch contains 380 normal and 20 defect frames. A spatial diagonal exposure gradient ramps from frame 400 to amplitude 0.35, with Gaussian blur increasing to sigma 1.2. Some view pools, especially C5 for certain categories, do not contain 380 distinct normal images. The builder therefore uses deterministic replacement sampling when needed and records duplicate source images in each row and manifest.
- **C** substitutes same-class, same-preferred-view defect images into two contiguous windows, frames 450–474 and 750–779, followed by sparse injections through frames 674 and 979. It preserves the 1,200-frame length. The injected defects increase the defect count to 128–134 frames per sequence, depending on how many original defects were replaced. C logs report target-class-versus-normal AUROC and target-class recall separately from the all-defect metrics.

| Method | B1 mean step recovery | C target AUROC, follow-up 1 | C target AUROC, follow-up 2 | C target recall, follow-up 1 | C target recall, follow-up 2 |
|---|---:|---:|---:|---:|---:|
| Static | 12.667 ± 17.028 | 0.740 ± 0.199 | 0.764 ± 0.162 | 0.488 ± 0.375 | 0.422 ± 0.367 |
| FramewiseIN | 27.800 ± 38.430 | 0.682 ± 0.188 | 0.704 ± 0.169 | 0.375 ± 0.280 | 0.326 ± 0.307 |
| CausalTPA | 18.867 ± 20.117 | 0.524 ± 0.258 | 0.559 ± 0.281 | 0.598 ± 0.407 | 0.647 ± 0.359 |
| FeatureEMA | 21.667 ± 38.357 | 0.747 ± 0.201 | 0.772 ± 0.161 | 0.471 ± 0.361 | 0.417 ± 0.373 |
| OfflineOracle | 21.533 ± 43.780 | 0.827 ± 0.184 | 0.832 ± 0.175 | 0.657 ± 0.376 | 0.650 ± 0.375 |

For C, FeatureEMA's same-class follow-up AUROC is slightly above Static's, while its same-class recall is slightly lower. This run therefore does not show the dramatic FeatureEMA-specific collapse expected from the poisoning hypothesis. The current patch update rule admits the lowest-distance half of patches, which may exclude the defect regions. A matched no-poison counterfactual would be needed to attribute any follow-up score change specifically to prototype poisoning.

Values are mean ± sample SD over categories and seeds. Full per-category/seed tables and all frame-level logs are in each `results/stream_A`, `results/stream_B1`, `results/stream_B2`, and `results/stream_C` directory. The combined aggregate is `results/stream_comparison.csv`.

## Artifacts

- Stream indices and transform manifests: `artifacts/realiad_drift_streams_v1/{B1,B2,C}`.
- DINOv2 feature caches: `artifacts/realiad_drift_features_v1/{B1,B2,C}`.
- Reproducible flow configuration: `configs/realiad_drift_streams.yaml`.
- Flow builder: `scripts/build_realiad_drift_streams.py`.
- Baseline evaluator: `scripts/eval_realiad_flows.py`.
- Existing Flow A results: `results/stream_A`.

The flow caches were generated and evaluated on physical GPUs 0, 2, and 3. Physical GPU 1 was not used. All 18 unit tests pass.

## Reproduction

Build the transformed image inputs and sequence indices:

```bash
./.venv/bin/python scripts/build_realiad_drift_streams.py --flows B1 B2 C
```

Build each feature cache on a permitted physical GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ./.venv/bin/python scripts/cache_realiad_patch_features.py \
  --sequence-index artifacts/realiad_drift_streams_v1/B1/sequences.csv \
  --output artifacts/realiad_drift_features_v1/B1 --device cuda:0 --physical-gpu 0

CUDA_VISIBLE_DEVICES=2 ./.venv/bin/python scripts/cache_realiad_patch_features.py \
  --sequence-index artifacts/realiad_drift_streams_v1/B2/sequences.csv \
  --output artifacts/realiad_drift_features_v1/B2 --device cuda:0 --physical-gpu 2

CUDA_VISIBLE_DEVICES=3 ./.venv/bin/python scripts/cache_realiad_patch_features.py \
  --sequence-index artifacts/realiad_drift_streams_v1/C/sequences.csv \
  --output artifacts/realiad_drift_features_v1/C --device cuda:0 --physical-gpu 3
```

Evaluate one flow by replacing `B1` in the command below with `B2` or `C`, and set its permitted physical GPU:

```bash
CUDA_VISIBLE_DEVICES=0 ./.venv/bin/python scripts/eval_realiad_flows.py \
  --flow B1 \
  --stream-root artifacts/realiad_drift_streams_v1/B1 \
  --feature-root artifacts/realiad_drift_features_v1/B1 \
  --reference-root artifacts/realiad_fewshot_stream_v1/dinov2_patch_features_fp16/references \
  --output results/stream_B1 --device cuda:0 --physical-gpu 0
```
