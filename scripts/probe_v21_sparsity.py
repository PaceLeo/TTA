"""Read-only spatial tail probe on the historical OursV2-Affine trajectory."""
import argparse
import csv

import numpy as np
import torch

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT,
    DEFAULT_SEEDS, PROJECT_ROOT, ReferenceFeatureStore, StreamFeatureStore, _load_reference_rows,
    _physical_gpu_index, _read_csv, _save_summary,
)
from cnsr_net_post.eval_stream import nearest_rank_threshold
from cnsr_net_post.forward_alignment import OursV2Affine

OUTPUT = PROJECT_ROOT / "results/ours_v21_probe"
EPS = 1e-6
FIELDS = ["frame_id", "score", "pred", "tau_0", "patch_q50", "patch_q75", "patch_q90", "z_bulk", "z_iqr"]


CALIB_OUTPUT = OUTPUT / "step1b"
CANDIDATES = ("r95", "r97", "z95")


def tail_candidates(score, d):
    q50, q95, q97 = np.quantile(d, (.50, .95, .97))
    return [
        score / max(q95, EPS),
        score / max(q97, EPS),
        (score - q95) / max(q95 - q50, EPS),
    ]


@torch.inference_mode()
def replay(flow, device_name, calib_probe=False):
    _physical_gpu_index(device_name, None)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    features = StreamFeatureStore(DEFAULT_FEATURE_ROOTS[flow])
    references = ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    root = DEFAULT_FLOW_ROOTS[flow]
    locations = _read_csv(features.feature_root / "sequence_feature_index.csv")
    output = CALIB_OUTPUT if calib_probe else OUTPUT
    fields = [*FIELDS[:4], *CANDIDATES] if calib_probe else FIELDS
    for category in DEFAULT_CATEGORIES:
        for seed in DEFAULT_SEEDS:
            frames = sorted((row for row in locations if row["category"] == category
                             and int(row["seed"]) == seed), key=lambda row: int(row["frame_index"]))
            if [int(row["frame_index"]) for row in frames] != list(range(1200)):
                raise ValueError(f"Incomplete {flow}/{category}/{seed}")
            proto, calib = _load_reference_rows(root / "prototype_reference.csv",
                                               root / "cold_start_calibration.csv", category, seed)
            model = OursV2Affine(gamma=0.95, seed=seed)
            model.init_from_p0(torch.stack([references.get(row, device) for row in proto]))
            calibration_scores = []
            calibration_rows = []
            for row in calib:
                score, distances = model.predict(references.get(row, device))
                calibration_scores.append(score)
                if calib_probe and flow == "A":
                    values = tail_candidates(score, distances.cpu().double().numpy())
                    calibration_rows.append(dict(image_path=row["image_path"], score=score,
                                                 **dict(zip(CANDIDATES, values, strict=True))))
            tau = nearest_rank_threshold(calibration_scores)
            name = f"{category}__seed{seed}.csv"
            if calibration_rows:
                _save_summary(output / "calib" / name, calibration_rows, list(calibration_rows[0]))
            path = output / "frames" / flow / name
            path.parent.mkdir(exist_ok=True, parents=True)
            temp = path.with_suffix(".partial")
            with temp.open("w", newline="", buffering=1) as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(fields)
                for i, location in enumerate(frames):
                    f = features.get(location, device)
                    score, distances = model.predict(f)
                    if distances.shape != (1369,):
                        raise ValueError("Expected 1369 patch distances")
                    d = distances.cpu().double().numpy()
                    if calib_probe:
                        values = tail_candidates(score, d)
                    else:
                        q50, q75, q90 = np.quantile(d, (.50, .75, .90))
                        bulk = (score - q90) / max(q90 - q50, EPS)
                        iqr = (score - q50) / max(q75 - q50, EPS)
                        values = [q50, q75, q90, bulk, iqr]
                    writer.writerow([i, score, int(score > tau), tau, *values])
                    model.update(f)
            temp.replace(path)
            print(flow, category, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", choices=["A", "B2", "C"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calib-probe", action="store_true", help="Collect step 1b candidates")
    args = parser.parse_args()
    replay(args.flow, args.device, args.calib_probe)
