"""Verify the matched four-flow runs and aggregate saved predictions and probes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_FLOW_ROOTS, DEFAULT_SEEDS, PROJECT_ROOT


SWITCH_WINDOWS = {
    "B1": [(500, 600), (600, 700)],
    "B2": [(300, 400), (400, 500), (700, 800), (800, 900)],
}
BATCHES = {"B1": [(0, 600), (600, 1200)], "B2": [(0, 400), (400, 800), (800, 1200)]}
BASELINES = ("Static", "FramewiseIN", "CausalTPA", "FeatureEMA", "OfflineOracle")
PROBES = ("coherence", "corr_ambiguity", "eff_weight_ratio", "abstained", "mean_gain", "theta_norm",
          "corr_distortion", "mean_observation_variance")


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def counts(labels, predictions):
    normal = labels == 0
    defects = labels == 1
    fp = int(predictions[normal].sum())
    tp = int(predictions[defects].sum())
    return dict(normals=int(normal.sum()), defects=int(defects.sum()), fp=fp, tp=tp,
                fpr=fp / normal.sum() if normal.any() else np.nan,
                recall=tp / defects.sum() if defects.any() else np.nan)


def grouped(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for group, runs in groups.items():
        result = dict(zip(keys, group), runs=len(runs))
        for name in metrics:
            values = [r[name] for r in runs if np.isfinite(r[name])]
            result[name + "_mean"] = np.mean(values) if values else np.nan
            result[name + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else np.nan
        if "tp" in runs[0]:
            for name in ("normals", "defects", "tp", "fp"):
                result[name] = sum(r[name] for r in runs)
            result["pooled_fpr"] = result["fp"] / result["normals"] if result["normals"] else np.nan
            result["pooled_recall"] = result["tp"] / result["defects"] if result["defects"] else np.nan
        out.append(result)
    return out


def verified_frames(path, summary, expected, ours):
    rows = read(path)
    ids = np.array([int(r["frame_id"]) for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    scores = np.array([float(r["score"]) for r in rows])
    preds = np.array([int(r["pred"]) for r in rows])
    thresholds = np.array([float(r["tau_0"]) for r in rows])
    if len(rows) != 1200 or int(summary["frame_count"]) != len(rows):
        raise ValueError(f"Incomplete stream: {path}")
    np.testing.assert_array_equal(ids, np.arange(len(rows)), err_msg=str(path))
    np.testing.assert_array_equal(labels, expected, err_msg=str(path))
    np.testing.assert_array_equal(thresholds, np.full(len(rows), float(summary["tau_0"])), err_msg=str(path))
    np.testing.assert_array_equal(preds, scores > thresholds, err_msg=str(path))
    np.testing.assert_allclose(roc_auc_score(labels, scores), float(summary["overall_auroc"]), atol=1e-12)
    np.testing.assert_allclose(preds[labels == 0].mean(), float(summary["overall_fpr"]), atol=1e-12)
    probes = {}
    if ours:
        probes = {k: np.array([float(r[k]) for r in rows]) for k in PROBES}
        if not all(np.isfinite(values).all() for values in probes.values()):
            raise ValueError(f"Non-finite probes in {path}")
        for k in ("coherence", "eff_weight_ratio", "mean_gain"):
            if not np.all((probes[k] >= 0) & (probes[k] <= 1)):
                raise ValueError(f"Out-of-range {k} in {path}")
        skipped = probes["abstained"].astype(bool)
        np.testing.assert_array_equal(probes["mean_gain"][skipped], np.zeros(skipped.sum()))
        previous = np.r_[0, probes["theta_norm"][:-1]]
        np.testing.assert_array_equal(probes["theta_norm"][skipped], previous[skipped])
    return labels, preds, probes


def check_spectra(path):
    ranks = read(path / "oursv1_residual_rank.csv")
    if len(ranks) != 30:
        raise ValueError(f"Incomplete B2 rank diagnostic in {path}")
    for row in ranks:
        level = row["matrix"]
        shape = (int(row["matrix_rows"]), int(row["matrix_columns"]))
        if shape != (380 * (1369 if level == "patch" else 1), 768) or int(row["normal_frame_count"]) != 380:
            raise ValueError(f"Incorrect shape for {row}")
        with np.load(path / "spectra" / f"OursV1__{row['category']}__seed{row['seed']}.npz") as source:
            singular = source[level]
            if singular.size != min(shape) or not np.all(np.diff(singular) <= 0):
                raise ValueError(f"Invalid singular values for {row}")
            energy = singular**2
            for k in (8, 16):
                np.testing.assert_allclose(energy[:k].sum() / energy.sum(), float(row[f"top{k}_energy"]))
    return ranks


def plot_b2(root, bins):
    fig = Figure(figsize=(13.4, 4.1), layout="constrained")
    fp, tp, spectrum = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.12]})
    colors = {"OursV1": "#006c70", "FeatureEMA": "#a64b22"}
    for ax, metric, title in ((fp, "pooled_fpr", "Normal-frame false alarms"),
                              (tp, "pooled_recall", "Defect-frame recall")):
        for method, color in colors.items():
            series = sorted((r for r in bins if r["method"] == method), key=lambda r: r["start"])
            ax.stairs([r[metric] for r in series], np.arange(0, 1201, 100), baseline=None,
                      label=method, color=color, linewidth=2.3)
        for event in (400, 800):
            ax.axvline(event, color="0.55", linestyle=":", linewidth=1)
        ax.set(xlim=(0, 1200), xticks=(0, 400, 800, 1200), xlabel="Stream frame (100-frame bins)", title=title)
        ax.legend(loc="lower right", frameon=False)
    for level, label, color in (("patch", "All patch innovations", "#006c70"),
                                ("frame", "Robust frame innovations", "#714b8b")):
        curves = []
        for file in sorted((root / "stream_B2/spectra").glob("OursV1__*.npz")):
            with np.load(file) as data:
                energy = data[level] ** 2
            curves.append(energy.cumsum() / energy.sum())
        x = np.arange(1, len(curves[0]) + 1)
        spectrum.plot(x, np.mean(curves, axis=0), color=color, linewidth=2.1, label=label)
        lo, hi = np.quantile(curves, [0.25, 0.75], axis=0)
        spectrum.fill_between(x, lo, hi, color=color, alpha=0.12)
    spectrum.set_xscale("log", base=2)
    spectrum.set(xticks=[1, 8, 16, 64, 256, 768], xticklabels=["1", "8", "16", "64", "256", "768"],
                 xlim=(1, 768), title="Cumulative residual energy", xlabel="Leading singular values")
    spectrum.legend(loc="lower right", frameon=False)
    for ax in (fp, tp, spectrum):
        ax.set_ylim(0, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(root / "b2_diagnostics.png", dpi=170, facecolor="white")


def summarize(root):
    run_rows, windows, probe_rows, b2_bins = [], [], [], []
    expected_keys = {(c, s) for c in DEFAULT_CATEGORIES for s in DEFAULT_SEEDS}
    for flow, stream_root in DEFAULT_FLOW_ROOTS.items():
        expected = defaultdict(dict)
        for r in read(stream_root / "sequences.csv"):
            expected[r["category"], int(r["seed"])][int(r["frame_index"])] = int(r["label"])
        source = root.parent / f"stream_{flow}"
        inputs = [(source, name, name) for name in BASELINES]
        inputs += [(root / f"stream_{flow}", "OursV1", "OursV1"),
                   (root / "scalar_gain" / f"stream_{flow}", "OursV1", "OursV1_scalar")]
        if flow == "B2":
            inputs.append((root / "unscaled_score/stream_B2", "OursV1", "OursV1_unscaled"))
        for folder, method, variant in inputs:
            summaries = [r for r in read(folder / "summary.csv") if r["method"] == method]
            if len(summaries) != 15 or {(r["category"], int(r["seed"])) for r in summaries} != expected_keys:
                raise ValueError(f"Missing category/seed combinations for {variant} in {folder}")
            for r in summaries:
                cat, seed = r["category"], int(r["seed"])
                key = dict(flow=flow, method=variant, category=cat, seed=seed)
                path = folder / "logs" / f"{method}__{cat}__seed{seed}.csv"
                expected_labels = [expected[cat, seed][i] for i in range(1200)]
                labels, preds, probes = verified_frames(path, r, expected_labels, method == "OursV1")
                metrics = {k: float(r[k]) for k in ("overall_auroc", "chunk_auroc_mean", "chunk_auroc_min",
                                                      "max_chunk_fpr", "update_ms")}
                run_rows.append({**key, **metrics, **counts(labels, preds)})
                if flow == "B2" and variant in ("OursV1", "FeatureEMA"):
                    for start in range(0, 1200, 100):
                        b2_bins.append({**key, "start": start, **counts(labels[start:start+100], preds[start:start+100])})
                for kind, ranges in (("switch_100", SWITCH_WINDOWS.get(flow, [])), ("phase", BATCHES.get(flow, []))):
                    for start, end in ranges:
                        windows.append({**key, "window": kind, "start": start, "end_exclusive": end,
                                        **counts(labels[start:end], preds[start:end])})
                if variant == "OursV1":
                    for start, end in [(0, 1200), *BATCHES.get(flow, [])]:
                        probe_rows.append({**key, "start": start, "end_exclusive": end,
                                           **{k: np.mean(v[start:end]) for k, v in probes.items()}})
            if flow == "B2" and method == "OursV1":
                check_spectra(folder)
    metrics = ["overall_auroc", "fpr", "recall", "chunk_auroc_mean", "chunk_auroc_min", "max_chunk_fpr", "update_ms"]
    write(root / "comparison.csv", grouped(run_rows, ["flow", "method"], metrics))
    write(root / "category_comparison.csv", grouped(run_rows, ["flow", "method", "category"], metrics))
    write(root / "transition_by_run.csv", windows)
    write(root / "transition_metrics.csv",
          grouped(windows, ["flow", "method", "window", "start", "end_exclusive"], ["fpr", "recall"]))
    write(root / "probes_by_category.csv",
          grouped(probe_rows, ["flow", "category", "start", "end_exclusive"], PROBES))
    plot_b2(root, grouped(b2_bins, ["method", "start"], ["fpr", "recall"]))
    print(f"Verified {len(run_rows)} logs, {len(run_rows) * 1200:,} predictions, and all B2 spectra.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "results/ours_v1")
    summarize(parser.parse_args().root)
