"""Fit each candidate on frozen Calib, then evaluate the six fixed rules on V2 replay."""
import json
from collections import defaultdict

import numpy as np

from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, _read_csv, _save_summary
from probe_v21_sparsity import CALIB_OUTPUT, CANDIDATES
from summarize_v21_sparsity import HISTORY


def calibrate():
    rules = []
    for category in DEFAULT_CATEGORIES:
        for seed in DEFAULT_SEEDS:
            rows = _read_csv(CALIB_OUTPUT / "calib" / f"{category}__seed{seed}.csv")
            if len(rows) != 20 or len({r["image_path"] for r in rows}) != 20:
                raise ValueError(f"Expected 20 individual Calib images for {category}/{seed}")
            for candidate in CANDIDATES:
                values = [float(r[candidate]) for r in rows]
                q50, q75, q85, q90 = np.quantile(values, (.50, .75, .85, .90))
                for level, z0 in [(75, q75), (85, q85)]:
                    rules.append(dict(category=category, seed=seed, candidate=candidate,
                                      calib_q=level, z0=z0, tau_z=max(q90 - q50, .05)))
    _save_summary(CALIB_OUTPUT / "calib_rules.csv", rules, list(rules[0]))
    return rules


def replay_groups(category, seed):
    for flow in ("A", "B2", "C"):
        name = f"{category}__seed{seed}.csv"
        rows = _read_csv(CALIB_OUTPUT / "frames" / flow / name)
        original = _read_csv(HISTORY / f"stream_{flow}" / "logs" / ("OursV2-Affine__" + name))
        if len(rows) != 1200:
            raise ValueError(f"Incomplete {flow}/{name}")
        for i, (row, orig) in enumerate(zip(rows, original, strict=True)):
            if row["frame_id"] != str(i) or any(row[k] != orig[k] for k in ("frame_id", "score", "pred", "tau_0")):
                raise ValueError(f"V2 replay mismatch at {flow}/{name}/{i}")
        ids = np.arange(len(rows))
        labels = np.array([int(r["label"]) for r in original])
        values = {c: np.array([float(r[c]) for r in rows]) for c in CANDIDATES}
        if flow == "A":
            yield "A_normal", labels == 0, values
        elif flow == "B2":
            for start in (400, 800):
                mask = (labels == 0) & (ids >= start) & (ids < start + 40)
                yield f"B2_{start}", mask, values
                if category == "mint" and start == 400:
                    yield "B2_400_mint", mask, values
        else:
            first = (labels == 1) & (ids >= 450) & (ids < 475)
            second = (labels == 1) & (ids >= 750) & (ids < 780)
            yield "C_450", first, values
            yield "C_750", second, values
            yield "C_burst", first | second, values


def main():
    rules = calibrate()
    totals = defaultdict(lambda: np.zeros(4))
    for category in DEFAULT_CATEGORIES:
        for seed in DEFAULT_SEEDS:
            group_rules = [r for r in rules if r["category"] == category and r["seed"] == seed]
            for cohort, mask, values in replay_groups(category, seed):
                for rule in group_rules:
                    candidate = rule["candidate"]
                    excess = values[candidate][mask] - rule["z0"]
                    alpha = .05 + .95 / (1 + (np.maximum(0., excess) / rule["tau_z"]) ** 2)
                    key = (candidate, rule["calib_q"], cohort)
                    totals[key] += (len(alpha), np.sum(excess > 0), np.sum(alpha <= .5), np.sum(alpha))

    metrics = {}
    for key, (n, cross, strong, alpha_sum) in totals.items():
        candidate, level, cohort = key
        metrics[key] = dict(candidate=candidate, calib_q=level, cohort=cohort, n=int(n),
                            n_above=int(cross), n_alpha_le_half=int(strong),
                            mean_alpha=alpha_sum/n, above_rate=cross/n, alpha_le_half_rate=strong/n)
    rows = list(metrics.values())
    _save_summary(CALIB_OUTPUT / "metrics.csv", rows, list(rows[0]))

    passed = []
    for candidate in CANDIDATES:
        for level in (75, 85):
            mint = metrics[candidate, level, "B2_400_mint"]
            burst = metrics[candidate, level, "C_burst"]
            if mint["alpha_le_half_rate"] < .30 and burst["above_rate"] >= .55:
                passed.append(dict(candidate=candidate, calib_q=level))
    verdict = dict(criteria={"mint_B2_400_alpha_le_half": "<0.30", "C_burst_above": ">=0.55"},
                   passing=passed)
    if len(passed) == 1:
        verdict["selected"] = passed[0]
    (CALIB_OUTPUT / "decision.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(verdict)


if __name__ == "__main__":
    main()
