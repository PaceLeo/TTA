"""Verify causal logs and compute paired online comparisons and fixed-threshold recovery curves."""
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, PROJECT_ROOT, _read_csv, _save_summary
from run_v21_online import HISTORY, ONLINE, ORACLES, OUTPUT


def aggregate(rows, keys, mean=(), counts=()):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, members in buckets.items():
        item = dict(zip(keys, key), runs=len(members))
        item.update({k: np.mean([r[k] for r in members]) for k in mean})
        item.update({k: sum(r[k] for r in members) for k in counts})
        result.append(item)
    return result


def save(file, rows):
    _save_summary(OUTPUT / file, rows, list(rows[0]))


def plot_recovery(curves):
    fig = Figure(figsize=(10, 4), layout="constrained")
    panels = fig.subplots(1, 2, sharey=True)
    for ax, cat in zip(panels, ("mint", "all")):
        for method, style in zip(ONLINE, ("o-", "s--", "^:", "D-.")):
            line = [r for r in curves if r["method"] == method and r["scope"] == cat]
            ax.plot([r["start"] + 4.5 for r in line], [r["fpr"] for r in line], style,
                    label=method, linewidth=1.7, markersize=4)
        ax.set_title("mint" if cat == "mint" else "Five-category mean")
        ax.set_xticks(range(400, 461, 10))
        ax.set_xlabel("Frame (10-frame bins)")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.25)
    panels[0].set_ylabel("Normal-frame FPR")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUTPUT / "b2_recovery.png", dpi=150)


def main():
    per_run, recovery, windows = [], [], []
    for flow in ("B2", "C"):
        methods = (*ONLINE, *ORACLES) if flow == "C" else ONLINE
        for cat in DEFAULT_CATEGORIES:
            for seed in DEFAULT_SEEDS:
                filename = f"{cat}__seed{seed}.csv"
                orig = _read_csv(HISTORY / f"stream_{flow}" / "logs" / ("OursV2-Affine__"+filename))
                old_scores = np.array([float(r["score"]) for r in orig])
                label = np.array([int(r["label"]) for r in orig])
                tau = float(orig[0]["tau_0"])
                base_auc = roc_auc_score(label, old_scores)
                static = _read_csv(PROJECT_ROOT / "results" / f"stream_{flow}" / "logs" / ("Static__"+filename))
                assert float(static[0]["tau_0"]) == tau
                for method in methods:
                    rows = _read_csv(OUTPUT / flow / method / filename)
                    assert len(rows) == len(orig) == 1200
                    assert all(r["frame_id"] == str(i) and r["label"] == orig[i]["label"]
                               and float(r["tau_0"]) == tau for i, r in enumerate(rows))
                    score = np.asarray([float(r["score"]) for r in rows])
                    pred = score > tau
                    alpha = np.asarray([float(r["alpha"]) for r in rows])
                    assert np.isfinite(score).all()
                    assert np.array_equal(pred, [int(r["pred"]) for r in rows])
                    if method == "V2":
                        assert np.array_equal(score, old_scores)
                    if method in ORACLES:
                        mask = np.zeros(1200, dtype=bool)
                        mask[450:475] = mask[750:780] = True
                        if method == ORACLES[1]:
                            mask = label == 1
                        assert np.array_equal(alpha, (~mask).astype(float))
                        prefix = np.flatnonzero(mask)[0] + 1
                        assert np.array_equal(score[:prefix], old_scores[:prefix])
                    key = dict(flow=flow, method=method, category=cat, seed=seed)
                    auc = roc_auc_score(label, score)
                    per_run.append(dict(**key, auroc=auc, delta=auc-base_auc))
                    if flow == "B2":
                        for start in range(400, 460, 10):
                            ix = np.arange(start, start+10)
                            ix = ix[label[ix] == 0]
                            recovery.append(dict(**key, start=start, n=len(ix), fp=pred[ix].sum(),
                                                 fpr=pred[ix].mean()))
                    else:
                        for begin, end, target in [(450,475,1), (750,780,1), (475,495,0), (780,800,0)]:
                            ix = np.arange(begin, end)
                            ix = ix[label[ix] == target]
                            windows.append(dict(**key, start=begin, end=end, label=target, n=len(ix),
                                                positive=pred[ix].sum(), strong=(alpha[ix] <= .5).sum(),
                                                lowered=(alpha[ix] < 1).sum(), score_sum=score[ix].sum()))
    save("per_run.csv", per_run)
    metrics = aggregate(per_run, ("flow","method"), ("auroc","delta"))
    by_cat = aggregate(per_run, ("flow","method","category"), ("auroc","delta"))
    save("auroc.csv", metrics)
    save("auroc_by_category.csv", by_cat)
    curve = []
    for scope in ("mint", "all"):
        selected = [r for r in recovery if scope == "all" or r["category"] == scope]
        for r in aggregate(selected, ("method","start"), ("fpr",), ("n","fp")):
            curve.append(dict(**r, scope=scope, pooled_fpr=r["fp"]/r["n"]))
    save("b2_recovery.csv", curve)
    plot_recovery(curve)
    totals = aggregate(windows, ("method","start","end","label"), counts=("n","positive","strong","lowered","score_sum"))
    for r in totals:
        r["positive_rate"] = r["positive"]/r["n"]
        r["mean_score"] = r.pop("score_sum")/r["n"]
    save("c_windows.csv", totals)


if __name__ == "__main__":
    main()
