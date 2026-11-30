"""Compare all four V2 configurations with the six historical methods on all four flows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_FLOW_ROOTS, DEFAULT_SEEDS, PROJECT_ROOT, V2_METHODS, _read_csv
from probe_b2_oracles import save_csv


ROOT = PROJECT_ROOT / "results/ours_v2"
BASELINES = ("Static", "FramewiseIN", "CausalTPA", "FeatureEMA", "OursV1", "OfflineOracle")
GAMMAS = (.95, .97)
CHUNKS = [(i, i+200) for i in range(0, 1200, 200)]
DRIFT = [(0, 200), (200, 600), (600, 1200)]
PHASES = {"A": CHUNKS, "B1": DRIFT, "B2": [(0, 400), (400, 800), (800, 1200)], "C": DRIFT}
C_WINDOWS = [(450, 475), (750, 780), (485, 675), (790, 980)]


def score_metrics(y, s, tau, native):
    norms, defects = s[y == 0], s[y == 1]
    fp, tp = int((norms > tau).sum()), int((defects > tau).sum())
    q = np.sort(norms)[int(np.ceil(.95 * len(norms))) - 1] if len(norms) else np.nan
    return dict(
        auroc=roc_auc_score(y, s) if len(norms) and len(defects) else np.nan,
        recall_at_5pct_fpr=(defects > q).mean() if len(norms) and len(defects) else np.nan,
        static_fpr=fp / len(norms) if len(norms) else np.nan,
        static_recall=tp / len(defects) if len(defects) else np.nan,
        native_fpr=(norms > native).mean() if len(norms) else np.nan,
        native_recall=(defects > native).mean() if len(defects) else np.nan,
        normals=len(norms), defects=len(defects), fp=fp, tp=tp,
    )


QUALITY = ["auroc", "recall_at_5pct_fpr", "static_fpr", "static_recall", "native_fpr", "native_recall"]


def aggregate(rows, by, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in by)].append(r)
    out = []
    for key, items in groups.items():
        result = dict(zip(by, key), runs=len(items))
        for k in metrics:
            v = np.array([r[k] for r in items])
            vals = v[np.isfinite(v)]
            result[k] = vals.mean() if len(vals) else np.nan
            result[k+"_sd"] = vals.std(ddof=1) if len(vals)>1 else np.nan
        for k in ("normals", "defects", "fp", "tp"):
            result[k] = sum(r[k] for r in items)
        result["pooled_fpr"] = result["fp"] / result["normals"] if result["normals"] else np.nan
        result["pooled_recall"] = result["tp"] / result["defects"] if result["defects"] else np.nan
        out.append(result)
    return out


def plot_recovery(root, traj):
    fig = Figure(figsize=(11.2, 6.2), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    series = [("FeatureEMA", "", "#785234", "-"), ("OursV2-Affine", .95, "#096864", "-"),
              ("OursV2-Affine", .97, "#096864", "--"), ("OursV2-Cluster", .95, "#404d94", "-"),
              ("OursV2-Cluster", .97, "#404d94", "--")]
    for j, event in enumerate((400, 800)):
        for i, metric in enumerate(("pooled_fpr", "pooled_recall")):
            ax = axes[i, j]
            for method, gamma, color, style in series:
                data = sorted((r for r in traj if r["event"]==event and r["method"]==method and r["gamma"]==gamma
                               and r["width"] == 20), key=lambda r: r["start"])
                edges = [r["start"]-event for r in data] + [data[-1]["end_exclusive"]-event]
                ax.stairs([r[metric] for r in data], edges, baseline=None, linewidth=1.6, linestyle=style,
                          color=color, label=f"{method} {gamma}".strip())
            ax.axvline(0, color="0.5", linestyle=":", linewidth=1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color=".88", lw=.6)
            ax.set(xlim=(-100, 400), ylim=(-.025, 1.03), xticks=[-100, 0, 100, 200, 300, 400])
            if i == 0:
                ax.set_title(f"B2 switch at frame {event}")
            if i == 1:
                ax.set_xlabel("Frames relative to switch")
            if j == 0:
                ax.set_ylabel("Normal-frame FPR" if i == 0 else "Defect-frame recall")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(root / "b2_recovery.png", dpi=165)


def summarize(root):
    results, segments, transitions = [], [], []
    for flow, stream_root in DEFAULT_FLOW_ROOTS.items():
        inputs = defaultdict(list)
        for r in _read_csv(stream_root / "sequences.csv"):
            inputs[r["category"], int(r["seed"])].append((int(r["frame_index"]), int(r["label"])))
        historical = root.parent / f"stream_{flow}"
        indexed = [(m, "", root.parent / "ours_v1" / f"stream_{flow}" if m == "OursV1" else historical)
                   for m in BASELINES]
        for gamma in GAMMAS:
            folder = root / f"gamma_{gamma}" / f"stream_{flow}"
            cfg = json.loads((folder / "run_config.json").read_text())
            if (cfg["ours_v2"]["gamma"] != gamma or cfg["flow"] != flow or cfg["max_frames_per_stream"]
                    or cfg["categories"] != DEFAULT_CATEGORIES or cfg["seeds"] != DEFAULT_SEEDS):
                raise ValueError(f"Inconsistent experiment configuration in {folder}")
            indexed.extend((m, gamma, folder) for m in V2_METHODS)
        summaries = {folder: {(r["method"], r["category"], int(r["seed"])): r for r in _read_csv(folder/"summary.csv")}
                     for folder in {v[2] for v in indexed}}
        t_static = summaries[historical]
        for cat in DEFAULT_CATEGORIES:
            for seed in DEFAULT_SEEDS:
                ids, labels = np.array(sorted(inputs[cat, seed])).T
                np.testing.assert_array_equal(ids, np.arange(1200))
                tau = float(t_static["Static", cat, seed]["tau_0"])
                for method, gamma, folder in indexed:
                    ref = summaries[folder][method, cat, seed]
                    native = float(ref["tau_0"])
                    rows = _read_csv(folder / "logs" / f"{method}__{cat}__seed{seed}.csv")
                    np.testing.assert_array_equal([int(r["frame_id"]) for r in rows], ids)
                    np.testing.assert_array_equal([int(r["label"]) for r in rows], labels)
                    s = np.array([float(r["score"]) for r in rows])
                    pred = np.array([int(r["pred"]) for r in rows])
                    np.testing.assert_array_equal(pred, s > native)
                    np.testing.assert_array_equal([float(r["tau_0"]) for r in rows], np.full(1200, native))
                    if method in V2_METHODS:
                        np.testing.assert_allclose(native, tau, atol=1e-7, rtol=0)
                        np.testing.assert_array_equal(pred, s > tau)
                        np.testing.assert_allclose(s[0], static_first, atol=1e-7, rtol=0)
                    if method == "Static":
                        static_first = s[0]
                    key = dict(flow=flow, category=cat, seed=seed, method=method, gamma=gamma)
                    overall = score_metrics(labels, s, tau, native)
                    np.testing.assert_allclose(overall["auroc"], float(ref["overall_auroc"]), atol=1e-12)
                    np.testing.assert_allclose(overall["native_fpr"], float(ref["overall_fpr"]), atol=1e-12)
                    minimum = {}
                    windows = [("chunk200", CHUNKS), ("phase", PHASES[flow])]
                    if flow == "C":
                        windows.append(("poison_followup", C_WINDOWS))
                    for kind, spans in windows:
                        aucs = []
                        for start, stop in spans:
                            detail = score_metrics(labels[start:stop], s[start:stop], tau, native)
                            segments.append({**key, "kind": kind, "start": start, "end_exclusive": stop, **detail})
                            if np.isfinite(detail["auroc"]):
                                aucs.append(detail["auroc"])
                        if kind != "poison_followup":
                            minimum["min_"+kind+"_auroc"] = min(aucs)
                    np.testing.assert_allclose(minimum["min_chunk200_auroc"], float(ref["chunk_auroc_min"]), atol=1e-12)
                    results.append({**key, "static_tau": tau, "native_tau": native, **overall, **minimum})
                    if flow == "B2":
                        for event in (400, 800):
                            for width in (20, 100):
                                for start in range(event-100, event+400, width):
                                    stop = start + width
                                    y = labels[start:stop]
                                    pp = s[start:stop] > tau
                                    norm, defect = (y == 0), (y == 1)
                                    transitions.append({**key, "event": event, "width": width, "start": start,
                                                        "end_exclusive": stop, "normals": int(norm.sum()),
                                                        "defects": int(defect.sum()), "fp": int(pp[norm].sum()),
                                                        "tp": int(pp[defect].sum())})
    methods = ["flow", "method", "gamma"]
    overall_metrics = [*QUALITY, "min_chunk200_auroc", "min_phase_auroc"]
    save_csv(root / "per_run.csv", results)
    save_csv(root / "comparison.csv", aggregate(results, methods, overall_metrics))
    save_csv(root / "by_category.csv", aggregate(results, methods+["category"], overall_metrics))
    save_csv(root / "segments_by_run.csv", segments)
    save_csv(root / "segments.csv", aggregate(segments, methods+["kind","start","end_exclusive"], QUALITY))
    save_csv(root / "b2_recovery_by_run.csv", transitions)
    traj = aggregate(transitions, methods+["event", "width", "start", "end_exclusive"], [])
    save_csv(root / "b2_recovery.csv", traj)
    plot_recovery(root, traj)
    print(f"Verified {len(results)} complete logs and {len(results)*1200:,} predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    summarize(parser.parse_args().root)
