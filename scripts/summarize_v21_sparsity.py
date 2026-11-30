"""Freeze the pooled A-normal gate first, then compare V2 spatial tails by cohort."""
import argparse
from collections import defaultdict
import json

import numpy as np
from scipy.stats import ks_2samp

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, PROJECT_ROOT, _read_csv, _save_summary
from probe_v21_sparsity import EPS, OUTPUT

HISTORY = PROJECT_ROOT / "results/ours_v2/gamma_0.95"
LOCK = OUTPUT / "gate.json"
PROBS = [.25, .50, .75, .90]


def verified_frames(flow, category, seed):
    name = f"{category}__seed{seed}.csv"
    measured = _read_csv(OUTPUT / "frames" / flow / name)
    history = _read_csv(HISTORY / f"stream_{flow}" / "logs" / ("OursV2-Affine__" + name))
    if len(measured) != 1200:
        raise ValueError(f"Incomplete {flow}/{name}")
    for idx, (row, orig) in enumerate(zip(measured, history, strict=True)):
        if row["frame_id"] != str(idx) or any(row[k] != orig[k] for k in ("frame_id", "score", "pred", "tau_0")):
            raise ValueError(f"Historical prediction mismatch at {flow}/{name}/{idx}")
        yield idx, int(orig["label"]), float(row["z_bulk"]), float(row["z_iqr"])


def freeze():
    normal = [
        bulk for category in DEFAULT_CATEGORIES for seed in DEFAULT_SEEDS
        for _, label, bulk, _ in verified_frames("A", category, seed) if label == 0
    ]
    q75, q90 = np.quantile(normal, [.75, .90])
    config = {
        "statistic": "z_bulk", "epsilon": EPS, "alpha_min": .05, "gamma": .95,
        "z0": q90, "tau_z": max(q90 - q75, EPS),
        "rule": "z0=q90, tau_z=max(q90-q75,epsilon), linear quantiles, pooled frames",
        "source": "historical OursV2-Affine gamma=0.95, flow A normal frames",
        "categories": DEFAULT_CATEGORIES, "seeds": DEFAULT_SEEDS, "normal_frames": len(normal),
        "normal_q75": q75, "normal_q90": q90,
    }
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != config:
            raise ValueError("Calibration differs from the existing lock")
    else:
        with LOCK.open("x") as handle:
            handle.write(json.dumps(config, indent=2) + "\n")
    return config


def groups(flow, i, label):
    if flow == "A":
        return ["A_normal"] if label == 0 else []
    if flow == "B2":
        if label:
            return ["B2_scattered", "B2_C_scattered"]
        if 400 <= i < 440 or 800 <= i < 840:
            return ["B2_onset", "B2_400_439" if i < 440 else "B2_800_839"]
        return []
    if label:
        if 450 <= i < 475 or 750 <= i < 780:
            return ["C_burst", "C_450_474" if i < 475 else "C_750_779"]
        return ["C_scattered", "B2_C_scattered"]
    return []


def summarize():
    config = json.loads(LOCK.read_text())
    cohorts = defaultdict(list)
    for flow in ("A", "B2", "C"):
        for category in DEFAULT_CATEGORIES:
            for seed in DEFAULT_SEEDS:
                for i, label, bulk, iqr in verified_frames(flow, category, seed):
                    for group in groups(flow, i, label):
                        for cat in (category, "all"):
                            cohorts[cat, group].append((bulk, iqr))
    a_normal = np.asarray(cohorts["all", "A_normal"])
    cutoffs = [config["z0"], np.quantile(a_normal[:, 1], .9)]
    rows = []
    for (category, cohort), sample in sorted(cohorts.items()):
        reference = np.asarray(cohorts[category, "A_normal"])
        for j, values in enumerate(np.array(sample).T):
            quantiles = np.quantile(values, PROBS)
            rows.append(dict(
                category=category, cohort=cohort, statistic=["z_bulk", "z_iqr"][j],
                n=len(sample), **dict(zip(("q25", "q50", "q75", "q90"), quantiles)),
                ks_to_A_normal=ks_2samp(values, reference[:, j], method="asymp").statistic
                    if cohort != "A_normal" else 0.0,
                fraction_above_global_A_q90=float(np.mean(values > cutoffs[j])),
            ))
    _save_summary(OUTPUT / "quantiles.csv", rows, list(rows[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "compare"])
    args = parser.parse_args()
    if args.stage == "freeze":
        print(json.dumps(freeze(), indent=2))
    else:
        summarize()
