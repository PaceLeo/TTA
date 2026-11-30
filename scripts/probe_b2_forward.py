"""B2 physical-item holdout gate for forward, P0-basis prototype alignment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analyze_b2_oracles import STAGES, group, metrics
from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, PROJECT_ROOT, _physical_gpu_index, _read_csv
from probe_b2_oracles import item_folds, load_b2_inputs, save_csv
from cnsr_net_post.forward_alignment import cluster_coordinates, pca_coordinates, solve_forward_ridge


OUTPUT = PROJECT_ROOT / "results/v2_forward_gate"
RIDGES = (0.001, 0.03, 0.3)
GATE_RIDGE = 0.03
MAX_PASSES = 12
CHUNK = 4


def p0_bases(p0, seed, ranks=(16, 32), k=32):
    coordinates, axes = pca_coordinates(p0, max(ranks))
    bases = {f"PCA{r}": coordinates[:, :r].contiguous() for r in ranks}
    bases[f"Cluster{k}"] = cluster_coordinates(p0, seed, k)
    return bases, axes


def ridge_fit(p0, design, frames, indices, matches, ridge, output_axes=None):
    # Center matched features and residuals so the global intercept stays unpenalized.
    h_dim, channels = design.shape[1], p0.shape[1]
    gram = p0.new_zeros((h_dim+1, h_dim+1), dtype=torch.float64)
    cross = p0.new_zeros((h_dim+1, channels), dtype=torch.float64)
    for ix, nearest in zip(indices.split(CHUNK), matches.split(CHUNK)):
        m = nearest.flatten()
        h = F.pad(design[m], (1, 0), value=1.)
        y = frames[ix].reshape(-1, channels) - p0[m]
        gram += h.T @ h
        cross += h.T @ y
    return solve_forward_ridge(gram, cross, ridge, output_axes)


class ForwardSegment:
    def __init__(self, frames, p0):
        self.frames = frames
        self.p0 = p0
        self.unit = F.normalize(frames, dim=2)
        self.base_dots = self.unit @ p0.T

    def match(self, indices, design, coefficients):
        # Evaluate cos(f, p + [1, phi(p)] @ coefficients). Only the bank changes.
        h = F.pad(design, (1, 0), value=1.)
        bank = self.p0 + h @ coefficients
        inv_norms = bank.norm(dim=1).clamp_min(1e-12).reciprocal()
        neighbours, scores = [], []
        for ix in indices.split(CHUNK):
            logits = self.base_dots[ix].flatten(0, 1)
            projections = self.unit[ix].flatten(0, 1) @ coefficients.T
            logits.addmm_(projections, h.T)
            sim, nearest = logits.mul_(inv_norms).max(1)
            distance = 1 - sim.reshape(len(ix), -1).clamp(-1, 1)
            scores.append(distance.topk(10, dim=1).values.mean(1))
            neighbours.append(nearest.reshape(len(ix), -1))
        return torch.cat(neighbours), torch.cat(scores)

    def fit(self, fit, initial_matches, design, ridge, axes=None):
        matches = initial_matches
        previous = None
        change = float("inf")
        for step in range(1, MAX_PASSES + 1):
            coef = ridge_fit(self.p0, design, self.frames, fit, matches, ridge, axes)
            if previous is not None:
                change = ((coef - previous).norm() / coef.norm().clamp_min(1e-12)).item()
                if change < 1e-3:
                    break
            if step < MAX_PASSES:
                matches, _ = self.match(fit, design, coef)
            previous = coef
        return coef, step, change


def settings():
    configs = [(name, lam, False) for name in ("PCA16", "PCA32", "Cluster32") for lam in RIDGES]
    # Separate sensitivity: restrict the slope's output directions to P0 as well.
    return configs + [("PCA32", GATE_RIDGE, True)]


def score_column(name, lam, restrict_output=False):
    return f"{name}{'_two_sided' if restrict_output else ''}_lambda{lam:g}"


def score_segment(rows, folds, store, p0, bases, axes, threshold, static_log):
    frames = p0.new_empty((len(rows), 1369, 768))
    for i, row in enumerate(rows):
        frames[i].copy_(store.get(row, p0.device))
    probe = ForwardSegment(frames, p0)
    indices = torch.arange(len(rows), device=p0.device)
    design = bases["PCA32"]
    nearest, static = probe.match(indices, design, p0.new_zeros((design.shape[1]+1, p0.shape[1])))
    np.testing.assert_allclose(static.cpu(), [float(r["score"]) for r in static_log], atol=2e-5, rtol=0)
    y = np.array([int(r["label"]) for r in rows])
    ids = np.array([r["sample_id"] for r in rows])
    if (y == 0).sum() != 380:
        raise ValueError("Incorrect segment composition")
    records = [dict(frame_id=int(r["frame_index"]), label=int(r["label"]), sample_id=r["sample_id"],
                    item_fold=int(f), static_score=s.item(), static_tau=threshold)
               for r, f, s in zip(rows, folds, static.cpu())]
    fits = []
    for heldout in (0, 1):
        train = (y == 0) & (folds != heldout)
        test = folds == heldout
        if set(ids[train]) & set(ids[test]):
            raise ValueError("Physical item overlap")
        train_idx = indices[torch.as_tensor(train, device=p0.device)]
        test_idx = indices[torch.as_tensor(test, device=p0.device)]
        for name, lam, both in settings():
            design = bases[name]
            coef, steps, change = probe.fit(train_idx, nearest[train_idx], design, lam, axes if both else None)
            _, score = probe.match(test_idx, design, coef)
            column = score_column(name, lam, both)
            for i, s in zip(np.flatnonzero(test), score.tolist()):
                records[i][column] = s
            fits.append(dict(model=column, heldout_fold=heldout, fit_normal_frames=int(train.sum()),
                             fit_items=len(set(ids[train])), scored_frames=int(test.sum()),
                             passes=steps, final_relative_change=change))
    return records, fits


@torch.inference_mode()
def run(args):
    _physical_gpu_index(args.device, None)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    streams, refs, store, ref_store = load_b2_inputs()
    for cat in args.categories:
        for seed in args.seeds:
            rows = sorted(streams[cat, seed], key=lambda r: int(r["frame_index"]))
            shots = [r for r in refs if r["category"] == cat and int(r["seed"]) == seed]
            if len(shots) != 4 or [int(r["frame_index"]) for r in rows] != list(range(1200)):
                raise ValueError("Invalid P0 or B2 stream")
            p0 = torch.cat([ref_store.get(r, device) for r in shots])
            bases, axes = p0_bases(p0, seed)
            fold = item_folds(rows, cat, seed)
            stem = f"{cat}__seed{seed}"
            logs = _read_csv(PROJECT_ROOT / "results/stream_B2/logs" / f"Static__{stem}.csv")
            tau, = set(float(r["tau_0"]) for r in logs)
            for seg in range(3):
                sl = slice(400*seg, 400*(seg+1))
                records, fits = score_segment(rows[sl], fold[sl], store, p0, bases, axes, tau, logs[sl])
                save_csv(args.output / "fits" / f"{stem}__s{seg}.csv", fits)
                save_csv(args.output / "scores" / f"{stem}__s{seg}.csv", records)
                print(f"{stem} segment {seg} complete", flush=True)


def summarize(root):
    results = []
    for cat in DEFAULT_CATEGORIES:
        for seed in DEFAULT_SEEDS:
            stem = f"{cat}__seed{seed}"
            rows = [r for seg in range(3) for r in _read_csv(root / "scores" / f"{stem}__s{seg}.csv")]
            old = [r for seg in range(3) for r in _read_csv(PROJECT_ROOT / "results/b2_oracle_probe/scores" / f"{stem}__s{seg}.csv")]
            np.testing.assert_array_equal([int(r["frame_id"]) for r in rows], np.arange(1200))
            for a, b in zip(rows, old, strict=True):
                if any(a[k] != b[k] for k in ("label", "sample_id", "item_fold")):
                    raise ValueError(f"B2 holdout differs from historical probe in {stem}")
            tau, = set(float(r["static_tau"]) for r in rows)
            y = np.array([int(r["label"]) for r in rows])
            for name, lam, both in settings():
                s = np.array([float(r[score_column(name, lam, both)]) for r in rows])
                if not np.isfinite(s).all():
                    raise ValueError("Missing oracle predictions")
                for j, stage in enumerate((*STAGES, "overall")):
                    ix = slice(400*j, 400*(j+1)) if j < 3 else slice(None)
                    results.append(dict(category=cat, seed=seed, basis=name, ridge=lam,
                                        output_basis="P0_PCA" if both else "full_channels", stage=stage,
                                        static_tau=tau, **metrics(y[ix], s[ix], tau)))
    fields = ["auroc", "fpr", "recall", "recall_at_5pct_fpr"]
    groups = ["basis", "ridge", "output_basis", "stage"]
    summary = group(results, groups, fields)
    save_csv(root / "per_run.csv", results)
    save_csv(root / "per_category.csv", group(results, groups + ["category"], fields))
    save_csv(root / "summary.csv", summary)
    main = next(r for r in summary if r["basis"] == "PCA32" and r["ridge"] == GATE_RIDGE
                and r["output_basis"] == "full_channels" and r["stage"] == "overall")
    decision = dict(direction="P0 -> stream", fixed_basis="P0-only centered PCA, standardized coordinates",
                    folds="same deterministic two folds by physical item as B2 oracle",
                    ridges=RIDGES, primary_ridge=GATE_RIDGE, primary_rank=32, max_passes=MAX_PASSES,
                    minimum_auroc=0.81, primary_auroc=main["auroc"], pass_gate=bool(main["auroc"] >= .81))
    (root / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", choices=DEFAULT_CATEGORIES, default=DEFAULT_CATEGORIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
    else:
        run(args)
