"""Fixed-gamma V2 sweep, score-stratified burst freezes, and passive inlier diagnostics."""
import argparse
import csv
from contextlib import ExitStack

import numpy as np
import torch

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT,
    DEFAULT_SEEDS, PROJECT_ROOT, ReferenceFeatureStore, StreamFeatureStore, _load_reference_rows,
    _physical_gpu_index, _read_csv, _save_summary,
)
from cnsr_net_post.eval_stream import nearest_rank_threshold
from cnsr_net_post.forward_alignment import OursV2Affine
from run_v21_online import burst

OUTPUT = PROJECT_ROOT / "results/ours_v2_inertia"
GAMMAS = {"0.985": .985, "0.99": .99, "0.995": .995}
DETECTED, SUBTLE = "Oracle-Freeze-Detected", "Oracle-Freeze-Subtle"
RATIOS = ["inlier_mean_ratio", "inlier_q95_ratio"]


def inlier_statistics(distances):
    ordered = np.sort(distances.detach().cpu().numpy().astype(np.float64))
    if ordered.size != 1369:
        raise ValueError("Expected 1369 patch distances")
    inliers = ordered[:-10]
    return np.array([inliers.mean(), np.quantile(inliers, .95)])


@torch.inference_mode()
def run(seed):
    _physical_gpu_index("cuda:0", None)
    device = torch.device("cuda:0")
    refs = ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    for flow in ("C", "B2", "A", "B1"):
        root = DEFAULT_FLOW_ROOTS[flow]
        store = StreamFeatureStore(DEFAULT_FEATURE_ROOTS[flow])
        locations = _read_csv(store.feature_root / "sequence_feature_index.csv")
        methods = dict(GAMMAS)
        if flow == "C":
            methods.update({DETECTED: .95, SUBTLE: .95})
        for cat in DEFAULT_CATEGORIES:
            frames = sorted((r for r in locations if r["category"] == cat and int(r["seed"]) == seed),
                            key=lambda r: int(r["frame_index"]))
            if [int(r["frame_index"]) for r in frames] != list(range(1200)):
                raise ValueError(f"Incomplete stream {flow}/{cat}/{seed}")
            proto, calib = _load_reference_rows(root / "prototype_reference.csv",
                                               root / "cold_start_calibration.csv", cat, seed)
            if (len(proto), len(calib)) != (4, 20):
                raise ValueError("Missing P0 or Calib")
            p0 = torch.stack([refs.get(r, device) for r in proto])
            models = {name: OursV2Affine(gamma=gamma, seed=seed) for name, gamma in methods.items()}
            for model in models.values():
                model.init_from_p0(p0)
            scores, statistics = [], []
            for row in calib:
                score, distances = models["0.995"].predict(refs.get(row, device))
                scores.append(score)
                statistics.append(inlier_statistics(distances))
            tau = nearest_rank_threshold(scores)
            medians = np.median(statistics, axis=0)
            if not np.all(np.isfinite(medians) & (medians > 0)):
                raise ValueError("Undefined frozen Calib denominator")
            filename = f"{cat}__seed{seed}.csv"
            calib_rows = [dict(image_path=r["image_path"], score=s, inlier_mean=m, inlier_q95=q)
                          for r, s, (m, q) in zip(calib, scores, statistics, strict=True)]
            _save_summary(OUTPUT / flow / "calib" / filename, calib_rows, list(calib_rows[0]))
            writers, paths = {}, {}
            with ExitStack() as stack:
                for name in models:
                    path = OUTPUT / flow / name / filename
                    path.parent.mkdir(exist_ok=True, parents=True)
                    paths[name] = path
                    writer = csv.writer(stack.enter_context(path.with_suffix(".partial").open(
                        "w", newline="", buffering=1)), lineterminator="\n")
                    writers[name] = writer
                    writer.writerow(["frame_id", "label", "score", "pred", "tau_0", "freeze"]
                                    + (RATIOS if name == "0.995" else []))
                for i, row in enumerate(frames):
                    f = store.get(row, device)
                    for name, model in models.items():
                        score, distances = model.predict(f)
                        pred = int(score > tau)
                        freeze = burst(i) and ((name == DETECTED and pred == 1)
                                               or (name == SUBTLE and pred == 0))
                        ratios = inlier_statistics(distances) / medians if name == "0.995" else []
                        writers[name].writerow([i, row["label"], score, pred, tau, int(freeze), *ratios])
                        model.update(f, alpha=0.0 if freeze else 1.0)
            for path in paths.values():
                path.with_suffix(".partial").replace(path)
            print(flow, cat, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=DEFAULT_SEEDS)
    run(parser.parse_args().seed)
