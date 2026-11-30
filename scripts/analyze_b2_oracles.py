"""Summarize B2 oracle fits, decompose AUROC pairs, and audit view coverage."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT, DEFAULT_SEEDS,
    PROJECT_ROOT, ReferenceFeatureStore, StreamFeatureStore, _physical_gpu_index, _read_csv,
)
from probe_b2_oracles import CLUSTERS, METHODS, OUTPUT, RIDGE, save_csv


BASELINES = ("Static", "FeatureEMA", "OfflineOracle")
STAGES = ("C1/C2", "C3/C4", "C5")


def metrics(labels, scores, threshold):
    pred = scores > threshold
    normal_scores = scores[labels == 0]
    rank = int(np.ceil(.95 * len(normal_scores))) - 1
    descriptive_cutoff = np.partition(normal_scores, rank)[rank]
    return dict(auroc=roc_auc_score(labels, scores), fpr=pred[labels == 0].mean(),
                recall=pred[labels == 1].mean(), normal_count=int((labels == 0).sum()),
                defect_count=int((labels == 1).sum()),
                recall_at_5pct_fpr=(scores[labels == 1] > descriptive_cutoff).mean())


def group(rows, keys, fields):
    sets = defaultdict(list)
    for row in rows:
        sets[tuple(row[k] for k in keys)].append(row)
    out = []
    for values, items in sets.items():
        entry = {**dict(zip(keys, values)), "runs": len(items)}
        for key in fields:
            vals = [r[key] for r in items]
            entry[key] = np.mean(vals)
            entry[key + "_sd"] = np.std(vals, ddof=1) if len(vals) > 1 else 0.
        out.append(entry)
    return out


def pairs(defects, normals):
    ref = np.sort(normals)
    lo = np.searchsorted(ref, defects, side="left")
    hi = np.searchsorted(ref, defects, side="right")
    return (lo + hi).mean() / (2 * len(normals))


def comparison_cells(key, y, seg, scores):
    cells = []
    total = int((y == 1).sum() * (y == 0).sum())
    for i, j in itertools.product(range(3), repeat=2):
        a, b = (y == 1) & (seg == i), (y == 0) & (seg == j)
        count = int(a.sum() * b.sum())
        values = {m: pairs(s[a], s[b]) for m, s in scores.items() if m in BASELINES}
        delta = values["OfflineOracle"] - values["FeatureEMA"]
        cells.append({**key, "defect_stage": STAGES[i], "normal_stage": STAGES[j], "pair_count": count,
                      "weight": count / total, **values, "gap": delta, "weighted_gap_pp": 100 * delta * count / total})
    for m in BASELINES:
        np.testing.assert_allclose(sum(r[m] * r["weight"] for r in cells), roc_auc_score(y, scores[m]), atol=1e-12)
    return cells


def oracle_reference_mask(rows, seed):
    # Replay the exact historical OfflineOracle reference draw, then exclude all same-source copies.
    rng = np.random.default_rng(seed)
    refs = set()
    for view in ("C1", "C2", "C3", "C4", "C5"):
        normals = [r for r in rows if r["view"] == view and r["label"] == "0"]
        for i in rng.choice(len(normals), size=4, replace=False):
            refs.add(normals[i]["source_image_path"])
    return np.array([r["source_image_path"] in refs for r in rows])


def optical_control(key, b_rows, a_rows, a_log, b_scores, threshold):
    # The identical pristine source and P0 make a paired optical contrast possible for Static.
    originals = {r["image_path"]: (int(r["label"]), float(l["score"]))
                 for r, l in zip(a_rows, a_log, strict=True)}
    if len(originals) != len(a_rows):
        raise ValueError("Unexpected duplicate within A")
    out = []
    for i, name in enumerate(STAGES):
        paired = [(int(r["label"]), originals[r["source_image_path"]], b_scores[j], r["source_image_path"])
                  for j, r in enumerate(b_rows) if j // 400 == i and r["source_image_path"] in originals]
        normals = [(original[1], observed, src) for label, original, observed, src in paired if label == 0]
        if not all(label == original[0] for label, original, _, _ in paired):
            raise ValueError("Paired source labels disagree")
        a, b = (np.array([r[j] for r in normals]) for j in (0, 1))
        out.append({**key, "stage": name, "normal_pairs": len(normals),
                    "distinct_normal_sources": len({r[2] for r in normals}), "defect_pairs": len(paired) - len(normals),
                    "raw_fp": int((a > threshold).sum()), "b2_fp": int((b > threshold).sum()),
                    "raw_normal_fpr": (a > threshold).mean(), "b2_normal_fpr": (b > threshold).mean(),
                    "mean_normal_score_delta": (b - a).mean(), "max_abs_normal_score_delta": np.abs(b - a).max()})
    return out


def paired_differences(rows):
    # Resample whole categories, keeping their three seeds paired. Enumerate all 5^5 resamples.
    full = {(r["method"], r["category"], r["seed"]): r["auroc"] for r in rows
            if r["stage"] == "overall" and r["protocol"] in ("item_oof", "logged")}
    draws = np.array(list(itertools.product(range(5), repeat=5)))
    contrasts = [(m, "GlobalShift") for m in ("MeanShift", "CORAL", "MatchedAffine32", "Cluster16", "Cluster32", "Cluster64")]
    contrasts += [(m, "FeatureEMA") for m in ("MatchedAffine32", "Cluster16")]
    contrasts += [("MatchedAffine32", m) for m in ("Cluster16", "Cluster32", "Cluster64", "OfflineOracle")]
    output = []
    for method, reference in contrasts:
        ds = np.array([[full[method, cat, s] - full[reference, cat, s] for s in DEFAULT_SEEDS]
                       for cat in DEFAULT_CATEGORIES])
        samples = ds.mean(1)[draws].mean(1)
        output.append(dict(method=method, reference=reference, mean_paired_delta=ds.mean(),
                           category_bootstrap_p025=np.quantile(samples, .025),
                           category_bootstrap_p975=np.quantile(samples, .975),
                           positive_runs=int((ds > 0).sum()), positive_categories=int((ds.mean(1) > 0).sum())))
    return output


def figure(root, summary, pair_table):
    names = ["Static", "FeatureEMA", "GlobalShift", "CORAL", "MatchedAffine32", "Cluster16", "Cluster32", "Cluster64", "OfflineOracle"]
    fig = Figure(figsize=(10.3, 4.9), layout="constrained")
    auc, pairs_ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.13, 1]})
    bars = []
    for name in names:
        row = next(r for r in summary if r["method"] == name and r["stage"] == "overall"
                   and r["protocol"] == ("logged" if name in BASELINES else "item_oof"))
        bars.append(row["auroc"])
    colors = ["#78818b" if n in BASELINES else "#136761" if not n.startswith("Cluster") else "#386899" for n in names]
    y = np.arange(len(names))
    auc.barh(y, np.asarray(bars) - 0.5, left=0.5, color=colors, height=.55)
    auc.set(yticks=y, yticklabels=names, xlim=(.50, .90), xlabel="Overall AUROC", title="Held-out items and logged baselines")
    auc.invert_yaxis()
    auc.axvline(.75, color=".38", linestyle=":", linewidth=.9)
    for i, v in enumerate(bars):
        auc.text(v + .006, i, f"{v:.3f}", fontsize=9, va="center")
    auc.spines[["top", "right"]].set_visible(False)
    values = np.array([[next(r["weighted_gap_pp"] for r in pair_table if r["defect_stage"] == a and r["normal_stage"] == b)
                        for b in STAGES] for a in STAGES])
    lim = np.abs(values).max()
    im = pairs_ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim))
    for (i, j), v in np.ndenumerate(values):
        pairs_ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color="white" if abs(v) > lim * .55 else "black")
    pairs_ax.set(xticks=range(3), xticklabels=STAGES, yticks=range(3), yticklabels=STAGES,
                 xlabel="Stage of normal frame", ylabel="Stage of defect frame", title="Contribution to Oracle - EMA gap")
    fig.colorbar(im, ax=pairs_ax, shrink=.73, label="AUROC percentage points")
    fig.savefig(root / "overview.png", dpi=170, facecolor="white")


@torch.inference_mode()
def c5_coverage_control(root, device_name):
    """Equal three-image P0 budgets on the exact same degraded C5 frames."""
    _physical_gpu_index(device_name, None)
    device = torch.device(device_name)
    torch.set_float32_matmul_precision("highest")
    store = StreamFeatureStore(DEFAULT_FEATURE_ROOTS["B2"])
    ref_store = ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    refs = _read_csv(DEFAULT_FLOW_ROOTS["B2"] / "prototype_reference.csv")
    indices = _read_csv(DEFAULT_FEATURE_ROOTS["B2"] / "sequence_feature_index.csv")
    results = []
    for cat, seed in itertools.product(DEFAULT_CATEGORIES, DEFAULT_SEEDS):
        shots = [r for r in refs if r["category"] == cat and int(r["seed"]) == seed]
        views = [r["view"] for r in shots]
        if "C5" not in views:
            continue
        units = F.normalize(torch.cat([ref_store.get(r, device) for r in shots]), dim=1)
        rows = sorted((r for r in indices if r["category"] == cat and int(r["seed"]) == seed
                       and int(r["frame_index"]) >= 800), key=lambda r: int(r["frame_index"]))
        if [int(r["frame_index"]) for r in rows] != list(range(800, 1200)):
            raise ValueError("Invalid C5 sequence")
        logs = _read_csv(PROJECT_ROOT / "results/stream_B2/logs" / f"Static__{cat}__seed{seed}.csv")[800:]
        if {r["view"] for r in logs} != {"C5"}:
            raise ValueError("Coverage control requires C5 frames")
        scores = []
        for start in range(0, len(rows), 4):
            frames = torch.stack([store.get(r, device) for r in rows[start:start+4]])
            per_shot = (F.normalize(frames, dim=2) @ units.T).reshape(len(frames), 1369, 4, 1369).amax(3)
            batch_scores = []
            for drop in (None, 0, 1, 2, 3):
                subset = per_shot if drop is None else per_shot[:, :, [i for i in range(4) if i != drop]]
                distances = 1 - subset.amax(2).clamp(-1, 1)
                batch_scores.append(distances.topk(10, dim=1).values.mean(dim=1))
            scores.append(torch.stack(batch_scores, dim=1).cpu().numpy())
        all_scores = np.concatenate(scores)
        y = np.array([int(r["label"]) for r in rows])
        np.testing.assert_allclose(all_scores[:, 0], [float(r["score"]) for r in logs], atol=2e-5)
        aucs = [roc_auc_score(y, all_scores[:, i+1]) for i in range(4)]
        missing = aucs[views.index("C5")]
        kept = np.mean([v for view, v in zip(views, aucs) if view != "C5"])
        results.append(dict(category=cat, seed=seed, p0_views=",".join(views), c5_removed_auc=missing,
                            c5_retained_auc=kept, paired_delta=kept-missing, normal_count=int((y == 0).sum()),
                            defect_count=int((y == 1).sum())))
        score_rows = []
        for i, r in enumerate(rows):
            record = {"frame_index": r["frame_index"], "label": r["label"], "all_four": all_scores[i, 0]}
            record.update({f"drop_{v}": all_scores[i, j+1] for j, v in enumerate(views)})
            score_rows.append(record)
        save_csv(root / "c5_control" / f"{cat}__seed{seed}.csv", score_rows)
    save_csv(root / "c5_matched_bank_ablation.csv", results)
    print(f"Completed paired C5 removal in {len(results)} eligible runs.")


def analyze(root):
    b_root, a_root = DEFAULT_FLOW_ROOTS["B2"], DEFAULT_FLOW_ROOTS["A"]
    refs = _read_csv(b_root / "prototype_reference.csv")
    if refs != _read_csv(a_root / "prototype_reference.csv"):
        raise ValueError("A and B2 P0 reference indices differ")
    a_index = defaultdict(list)
    for row in _read_csv(a_root / "sequences.csv"):
        a_index[row["category"], int(row["seed"])].append(row)
    b_index = defaultdict(list)
    for row in _read_csv(b_root / "sequences.csv"):
        b_index[row["category"], int(row["seed"])].append(row)
    history = PROJECT_ROOT / "results"
    logged_summary = {(r["category"], int(r["seed"]), r["method"]): r
                      for r in _read_csv(history / "stream_B2/summary.csv")}
    out, cells, coverage, sensitivity, optics = [], [], [], [], []
    max_static_error = 0.
    for cat, seed in itertools.product(DEFAULT_CATEGORIES, DEFAULT_SEEDS):
        key = dict(category=cat, seed=seed)
        stem = f"{cat}__seed{seed}"
        rows, fit_records = [], []
        for i in range(3):
            rows.extend(_read_csv(root / "scores" / f"{stem}__s{i}.csv"))
            fit_records.extend(_read_csv(root / "fits" / f"{stem}__s{i}.csv"))
        idx = np.array([int(r["frame_index"]) for r in rows])
        np.testing.assert_array_equal(idx, np.arange(1200))
        b_rows = sorted(b_index[cat, seed], key=lambda r: int(r["frame_index"]))
        for item, orig in zip(rows, b_rows, strict=True):
            if any(item[k] != orig[k] for k in ("label", "view", "sample_id", "source_image_path")):
                raise ValueError(f"Wrong B2 inputs in {stem}")
        y = np.array([int(r["label"]) for r in rows])
        seg = idx // 400
        fold = np.array([int(r["item_fold"]) for r in rows])
        ids = np.array([r["sample_id"] for r in rows])
        if set(ids[fold == 0]) & set(ids[fold == 1]) or len(fit_records) != 9:
            raise ValueError(f"Invalid folds in {stem}")
        for i in range(3):
            for j, name in enumerate(("all", "0", "1")):
                meta = fit_records[3*i+j]
                use = (seg == i) & (y == 0)
                if name != "all":
                    use &= fold != int(name)
                if (int(meta["fit_normal_frames"]) != use.sum() or meta["heldout_fold"] != name
                        or int(meta["fit_physical_ids"]) != len(set(ids[use]))):
                    raise ValueError(f"Fit support mismatch in {stem}")
        views = sorted(r["view"] for r in refs if r["category"] == cat and int(r["seed"]) == seed)
        has_c5 = "C5" in views
        coverage.append({**key, "p0_views": ",".join(views), "p0_has_c5": int(has_c5)})
        scores, cutoffs = {}, {}
        for m in BASELINES:
            log = _read_csv(history / "stream_B2/logs" / f"{m}__{stem}.csv")
            np.testing.assert_array_equal(idx, [int(r["frame_id"]) for r in log])
            np.testing.assert_array_equal(y, [int(r["label"]) for r in log])
            scores[m] = np.array([float(r["score"]) for r in log])
            cutoffs[m] = float(log[0]["tau_0"])
            np.testing.assert_array_equal(scores[m] > cutoffs[m], [int(r["pred"]) for r in log])
            np.testing.assert_allclose(roc_auc_score(y, scores[m]), float(logged_summary[cat, seed, m]["overall_auroc"]))
        zero = np.array([float(r["static_check"]) for r in rows])
        err = np.max(np.abs(zero - scores["Static"]))
        if err > 2e-5:
            raise ValueError(f"Zero shift does not reproduce Static on {stem}: {err}")
        max_static_error = max(max_static_error, err)
        cells.extend(comparison_cells(key, y, seg, scores))
        keep = ~oracle_reference_mask(b_rows, seed)
        sensitivity.append({**key, "excluded_source_frames": int((~keep).sum()),
                            **{m: roc_auc_score(y[keep], s[keep]) for m, s in scores.items()}})
        a_log = _read_csv(history / "stream_A/logs" / f"Static__{stem}.csv")
        a_rows = sorted(a_index[cat, seed], key=lambda r: int(r["frame_index"]))
        np.testing.assert_array_equal([int(r["frame_index"]) for r in a_rows], [int(r["frame_id"]) for r in a_log])
        np.testing.assert_array_equal([r["label"] for r in a_rows], [r["label"] for r in a_log])
        np.testing.assert_allclose(float(a_log[0]["tau_0"]), cutoffs["Static"], atol=2e-5)
        optics.extend(optical_control(key, b_rows, a_rows, a_log, scores["Static"], cutoffs["Static"]))
        for protocol, names in (("logged", BASELINES), ("all_normal_fit", METHODS), ("item_oof", METHODS)):
            for name in names:
                if protocol == "logged":
                    s, threshold = scores[name], cutoffs[name]
                else:
                    s = np.array([float(r[f"{protocol}_{name}"]) for r in rows])
                    threshold = cutoffs["Static"]
                if not np.isfinite(s).all():
                    raise ValueError(f"Invalid scores: {stem}, {protocol}, {name}")
                for i, stage in enumerate((*STAGES, "overall")):
                    subset = seg == i if i < 3 else np.ones(len(seg), dtype=bool)
                    out.append({**key, "p0_has_c5": int(has_c5), "protocol": protocol, "method": name,
                                "stage": stage, "threshold": threshold, **metrics(y[subset], s[subset], threshold)})
    fields = ["auroc", "fpr", "recall", "recall_at_5pct_fpr"]
    save_csv(root / "per_run.csv", out)
    summary = group(out, ["protocol", "method", "stage"], fields)
    save_csv(root / "summary.csv", summary)
    save_csv(root / "per_category.csv", group(out, ["protocol", "method", "category", "stage"], fields))
    save_csv(root / "paired_differences.csv", paired_differences(out))
    save_csv(root / "pair_cells_by_run.csv", cells)
    pair_table = group(cells, ["defect_stage", "normal_stage"], ["weight", *BASELINES, "gap", "weighted_gap_pp"])
    save_csv(root / "pair_decomposition.csv", pair_table)
    save_csv(root / "p0_coverage.csv", coverage)
    save_csv(root / "c5_strata.csv", group([r for r in out if r["stage"] == "C5"],
                                           ["p0_has_c5", "protocol", "method"], fields))
    save_csv(root / "oracle_self_match_sensitivity.csv", sensitivity)
    save_csv(root / "matched_clean_optics.csv", optics)
    pooled = []
    for name in STAGES:
        subset = [r for r in optics if r["stage"] == name]
        row = {k: sum(r[k] for r in subset) for k in ("normal_pairs", "defect_pairs", "raw_fp", "b2_fp")}
        pooled.append({"stage": name, **row, "raw_fpr": row["raw_fp"]/row["normal_pairs"],
                       "b2_fpr": row["b2_fp"]/row["normal_pairs"]})
    save_csv(root / "matched_clean_optics_summary.csv", pooled)
    figure(root, summary, pair_table)
    settings = fit_records[0]
    config = dict(flow="B2", categories=DEFAULT_CATEGORIES, seeds=DEFAULT_SEEDS, stream_frames=18000,
                  image_score="top-10 mean patch cosine nearest-neighbour distance, fixed raw P0",
                  method_names=METHODS, clusters=CLUSTERS, global_passes=int(settings.get("global_max_passes", 6)),
                  cluster_passes=int(settings.get("cluster_max_passes", 5)), rtol=float(settings.get("relative_tolerance", 0)),
                  ridge_over_mean_eigenvalue=RIDGE, matched_affine_rank=32, oracle_threshold="Static cold-start tau_0",
                  oof="two deterministic physical-item folds, fit only true normals from other fold in same segment",
                  full_fit="all 380 labeled clean frames in segment; scores include these normals",
                  max_abs_static_score_error=max_static_error, actual_fit_count=len(coverage)*3*3,
                  cluster_init="spherical farthest-first followed by at most 50 Lloyd iterations")
    (root / "protocol.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Checked 15 runs, 45 segments and 135 fit sets. Maximum absolute Static score error {max_static_error:.3g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--c5-control-only", action="store_true", help="Run the equal three-shot C5 bank ablation")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.c5_control_only:
        c5_coverage_control(args.output, args.device)
    else:
        analyze(args.output)
