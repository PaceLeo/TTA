"""Audit V2 slow-inertia runs and tabulate paired comparisons and inlier distributions."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, PROJECT_ROOT, _read_csv, _save_summary
from run_v2_inertia import DETECTED, SUBTLE, GAMMAS, OUTPUT, RATIOS


def col(rows, field, dtype=float):
    return np.array([r[field] for r in rows], dtype=dtype)


def save(name, rows):
    _save_summary(OUTPUT / name, rows, list(rows[0]))


def load_run(flow, method, name):
    results = PROJECT_ROOT / "results"
    if method in ("0.95", "0.97"):
        return _read_csv(results / "ours_v2" / ("gamma_"+method) / ("stream_"+flow)
                         / "logs" / ("OursV2-Affine__"+name))
    if method == "FeatureEMA":
        return _read_csv(results / ("stream_"+flow) / "logs" / ("FeatureEMA__"+name))
    if method == "Oracle-Burst-Freeze":
        return _read_csv(results / "ours_v21_online" / flow / method / name)
    return _read_csv(OUTPUT / flow / method / name)


def grouped(rows, keys):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    return buckets


def summarize():
    metrics, recover, interventions = [], [], []
    samples = defaultdict(list)
    idx = np.arange(1200)
    first = (idx >= 450) & (idx < 475)
    second = (idx >= 750) & (idx < 780)
    windows = first | second
    for flow in ("A", "B1", "B2", "C"):
        methods = ["0.95", "0.97", *GAMMAS, "FeatureEMA"]
        if flow == "C":
            methods += [DETECTED, SUBTLE, "Oracle-Burst-Freeze"]
        for cat in DEFAULT_CATEGORIES:
            for seed in DEFAULT_SEEDS:
                name = f"{cat}__seed{seed}.csv"
                baseline = load_run(flow, "0.95", name)
                base = col(baseline, "score")
                labels = col(baseline, "label", int)
                static = _read_csv(PROJECT_ROOT / "results" / ("stream_"+flow) / "logs" / ("Static__"+name))
                tau = float(static[0]["tau_0"])
                for method in methods:
                    rows = load_run(flow, method, name)
                    assert len(rows) == 1200 and np.array_equal(idx, col(rows, "frame_id", int))
                    assert np.array_equal(labels, col(rows, "label", int))
                    score = col(rows, "score")
                    pred = score > tau
                    assert np.isfinite(score).all()
                    if method != "FeatureEMA":
                        assert (col(rows, "tau_0") == tau).all() and np.array_equal(pred, col(rows, "pred", int))
                        assert score[0] == base[0]
                    key = dict(flow=flow, category=cat, seed=seed, method=method)
                    metrics.append(dict(**key, auroc=roc_auc_score(labels, score)))
                    if flow == "C" and method in (DETECTED, SUBTLE, "Oracle-Burst-Freeze", "0.95"):
                        assert labels[windows].all()
                        mask = np.zeros(len(idx), dtype=bool)
                        if method in (DETECTED, SUBTLE):
                            mask = windows & (pred if method == DETECTED else ~pred)
                            assert np.array_equal(mask, col(rows, "freeze", int))
                            stop = next(iter(np.flatnonzero(mask)), len(idx)-1) + 1
                            assert np.array_equal(base[:stop], score[:stop])
                        if method == "Oracle-Burst-Freeze":
                            mask = windows
                            assert np.array_equal(mask, col(rows, "alpha") == 0)
                        interventions.append(dict(**key, n=windows.sum(), frozen=mask.sum(),
                                                  detected=pred[windows].sum(), auroc=metrics[-1]["auroc"]))
                    if flow == "B2" and method != "FeatureEMA":
                        for start, end in [(400,500), *((a,a+20) for a in range(400,500,20))]:
                            normal = (idx >= start) & (idx < end) & (labels == 0)
                            recover.append(dict(**key, start=start, end=end, n=normal.sum(), fp=pred[normal].sum(),
                                                fpr=pred[normal].mean()))
                    if method != "0.995":
                        continue
                    assert not col(rows, "freeze", int).any()
                    cohorts = {
                        "A": [("A_normal", labels == 0)],
                        "B2": [("B2_400", (idx >= 400) & (idx < 440) & (labels == 0)),
                               ("B2_800", (idx >= 800) & (idx < 840) & (labels == 0))],
                        "B1": [],
                        "C": [("C_450", first), ("C_750", second), ("C_burst", windows)],
                    }
                    for ratio in RATIOS:
                        v = col(rows, ratio)
                        assert np.isfinite(v).all() and (v >= 0).all()
                        for cohort, mask in cohorts[flow]:
                            for scope in (cat, "all"):
                                samples[ratio,scope,cohort].append(v[mask])

    save("per_run.csv", metrics)
    averages = []
    for (flow, method), runs in grouped(metrics, ("flow","method")).items():
        for scope in ["all", *DEFAULT_CATEGORIES]:
            selected = [r for r in runs if scope == "all" or r["category"] == scope]
            averages.append(dict(flow=flow, method=method, scope=scope, runs=len(selected),
                                 auroc=np.mean([r["auroc"] for r in selected])))
    save("auroc.csv", averages)

    summaries = []
    for (method, start, end), runs in grouped(recover, ("method","start","end")).items():
        for scope in ["all", *DEFAULT_CATEGORIES]:
            sel = [r for r in runs if scope == "all" or r["category"] == scope]
            n, fp = sum(r["n"] for r in sel), sum(r["fp"] for r in sel)
            summaries.append(dict(method=method, start=start, end_exclusive=end, scope=scope, n=n,
                                  fp=fp, macro_fpr=np.mean([r["fpr"] for r in sel]), pooled_fpr=fp/n))
    save("b2_recovery.csv", summaries)
    oracle = []
    for (method,), runs in grouped(interventions, ("method",)).items():
        oracle.append(dict(method=method, n=sum(r["n"] for r in runs), frozen=sum(r["frozen"] for r in runs),
                           detected=sum(r["detected"] for r in runs), auroc=np.mean([r["auroc"] for r in runs])))
    save("c_freeze.csv", oracle)
    quantiles = []
    for (ratio,scope,cohort), arrays in samples.items():
        v = np.concatenate(arrays)
        quantiles.append(dict(ratio=ratio, scope=scope, cohort=cohort, n=len(v),
                              **dict(zip(("q25","q50","q75","q90"), np.quantile(v,[.25,.5,.75,.9])))))
    save("inlier_quantiles.csv", quantiles)
    labels = {"A_normal": "A 正常", "B2_400": "B2 正常 400–439",
              "B2_800": "B2 正常 800–839", "C_450": "C 缺陷 450–474",
              "C_750": "C 缺陷 750–779", "C_burst": "C 两窗合并"}
    table = {(r["scope"], r["cohort"], r["ratio"]): r for r in quantiles}
    lines = ["# γ=0.995 的帧内距离比值", "",
             "每组三种子按帧合并。对每一帧剔除距离最大的 10 个 Patch，分别用该类别、该种子 20 张冻结 Calib 图的相应统计量中位数作分母。每格依次为 q25 / q50 / q75 / q90。", ""]
    for scope in ["all", *DEFAULT_CATEGORIES]:
        lines.extend(["## " + ("五类合并" if scope == "all" else scope), "",
                      "| 帧组 | 帧数 | 内点均值比 | 内点 q95 比 |", "|---|---:|---|---|"])
        for cohort, label in labels.items():
            cell = []
            for field in RATIOS:
                r = table[scope, cohort, field]
                cell.append(" / ".join(f"{r[q]:.3f}" for q in ("q25","q50","q75","q90")))
            lines.append(f"| {label} | {r['n']} | " + " | ".join(cell) + " |")
        lines.append("")
    (OUTPUT / "inlier_quantiles.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summarize()
