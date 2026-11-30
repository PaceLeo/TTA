"""Online counterfactuals on the two Real-IAD flows, using the historical V2 predictor."""
import argparse
import csv

import numpy as np
import torch

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT,
    DEFAULT_SEEDS, PROJECT_ROOT, ReferenceFeatureStore, StreamFeatureStore, _load_reference_rows,
    _physical_gpu_index, _read_csv,
)
from cnsr_net_post.eval_stream import nearest_rank_threshold
from cnsr_net_post.forward_alignment import OursV2Affine

OUTPUT = PROJECT_ROOT / "results/ours_v21_online"
HISTORY = PROJECT_ROOT / "results/ours_v2/gamma_0.95"
ORACLES = ("Oracle-Burst-Freeze", "Oracle-AllDefect-Freeze")
ONLINE = ("V2", "Gate", "Soft", "Gate-Soft")


def r97(score, distances):
    q97 = np.quantile(distances.cpu().double().numpy(), .97)
    return score / max(q97, 1e-6)


def burst(i):
    return 450 <= i < 475 or 750 <= i < 780


@torch.inference_mode()
def run(flow, seed, methods):
    _physical_gpu_index("cuda:0", None)
    device = torch.device("cuda:0")
    refs = ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    store = StreamFeatureStore(DEFAULT_FEATURE_ROOTS[flow])
    locations = _read_csv(store.feature_root / "sequence_feature_index.csv")
    root = DEFAULT_FLOW_ROOTS[flow]
    for category in DEFAULT_CATEGORIES:
        frames = sorted((r for r in locations if r["category"] == category and int(r["seed"]) == seed),
                        key=lambda row: int(row["frame_index"]))
        if [int(r["frame_index"]) for r in frames] != list(range(1200)):
            raise ValueError(f"Incomplete stream {flow}/{category}/{seed}")
        proto, calib = _load_reference_rows(root / "prototype_reference.csv",
                                           root / "cold_start_calibration.csv", category, seed)
        if (len(proto), len(calib)) != (4, 20):
            raise ValueError("Missing P0 or Calib")
        p0 = torch.stack([refs.get(r, device) for r in proto])
        for method in methods:
            model = OursV2Affine(gamma=.95, seed=seed)
            model.init_from_p0(p0)
            calib_scores, ratios = [], []
            for row in calib:
                score, distances = model.predict(refs.get(row, device))
                calib_scores.append(score)
                ratios.append(r97(score, distances))
            tau = nearest_rank_threshold(calib_scores)
            q50, z0, q90 = np.quantile(ratios, [.5, .75, .9])
            width = max(q90 - q50, .05)
            path = OUTPUT / flow / method / f"{category}__seed{seed}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".partial")
            with tmp.open("w", newline="", buffering=1) as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["frame_id", "label", "score", "pred", "tau_0", "alpha", "r97", "z0", "tau_z"])
                for i, row in enumerate(frames):
                    features = store.get(row, device)
                    score, distances = model.predict(features)
                    prediction = int(score > tau)
                    alpha, ratio = 1., ""
                    if method in ("Gate", "Gate-Soft"):
                        ratio = r97(score, distances)
                        alpha = .05 + .95 / (1 + (max(0, ratio - z0) / width) ** 2)
                    elif method == "Oracle-Burst-Freeze":
                        alpha = float(not burst(i))
                    elif method == "Oracle-AllDefect-Freeze":
                        alpha = float(int(row["label"]) == 0)
                    writer.writerow([i, row["label"], score, prediction, tau, alpha, ratio, z0, width])
                    model.update(features, alpha=alpha, soft_tail=method in ("Soft", "Gate-Soft"))
            tmp.replace(path)
            print(flow, category, seed, method, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=DEFAULT_SEEDS)
    parser.add_argument("--phase", required=True, choices=["oracles", "online"])
    args = parser.parse_args()
    if args.phase == "oracles":
        run("C", args.seed, ORACLES)
    else:
        for flow in ("B2", "C"):
            run(flow, args.seed, ONLINE)
