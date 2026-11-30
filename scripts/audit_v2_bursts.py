"""CPU-only attribution and same-view audit of the two C bursts."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from build_realiad_fewshot_streams import _read_mask_area
from eval_realiad_flows import PROJECT_ROOT, DEFAULT_CATEGORIES, DEFAULT_SEEDS, _read_csv, _save_summary

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "v2_base_screen"
INERTIA = RESULTS / "ours_v2_inertia"
WINDOWS = [(450,475),(750,780)]


def logs(flow, method, cat, seed):
    root = RESULTS / ("ours_v2/gamma_0.95" if method == "OursV2-Affine" else "") / f"stream_{flow}/logs"
    return _read_csv(root / f"{method}__{cat}__seed{seed}.csv")


def save(name, rows):
    _save_summary(OUT / name, rows, list(rows[0]))


def main():
    oracle = {(r["category"],int(r["seed"]),r["method"]):float(r["auroc"])
              for r in _read_csv(INERTIA/"per_run.csv") if r["flow"] == "C"}
    accounting = []
    for cat in DEFAULT_CATEGORIES:
        data = defaultdict(list)
        for seed in DEFAULT_SEEDS:
            for method in ("Static","FeatureEMA","OursV2-Affine"):
                for flow in ("B1","C"):
                    rows = logs(flow,method,cat,seed)
                    auc = roc_auc_score([int(r["label"]) for r in rows], [float(r["score"]) for r in rows])
                    data[f"{method}_{flow}"].append(auc)
                data[f"{method}_delta"].append(auc-data[f"{method}_B1"][-1])
            static = logs("C","Static",cat,seed)
            v2 = logs("C","OursV2-Affine",cat,seed)
            assert [r["image_path"] for r in static] == [r["image_path"] for r in v2]
            delta = np.array([float(v["score"])-float(s["score"]) for v,s in zip(v2,static,strict=True)])
            for start,end in WINDOWS:
                data[f"late_minus_early_{start}"].append(delta[end-10:end].mean()-delta[start:start+5].mean())
            for kind in ("Burst-Freeze","Freeze-Subtle"):
                data[kind].append(oracle[cat,seed,"Oracle-"+kind]-oracle[cat,seed,"0.95"])
        result = {k:np.mean(v) for k,v in data.items()}
        accounting.append(dict(category=cat, **result, subtle_share=result["Freeze-Subtle"]/result["Burst-Freeze"]))
    save("category_attribution.csv",accounting)

    c_manifest = _read_csv(PROJECT_ROOT/"artifacts/realiad_drift_streams_v1/C/sequences.csv")
    coverage = _read_csv(RESULTS/"b2_oracle_probe/p0_coverage.csv")
    details = []
    for seed in DEFAULT_SEEDS:
        cat = "pcb"
        seq = [r for r in c_manifest if r["category"] == cat and int(r["seed"]) == seed]
        covered = next(r["p0_views"].split(",") for r in coverage if r["category"]==cat and int(r["seed"])==seed)
        aligned = {}
        for flow in ("A","B1","C"):
            frame = logs(flow,"OursV2-Affine",cat,seed)
            ratios = _read_csv(INERTIA/flow/"0.995"/f"pcb__seed{seed}.csv")
            assert [r["frame_id"] for r in frame] == [r["frame_id"] for r in ratios] == list(map(str,range(1200)))
            aligned[flow] = [(int(r["frame_id"]),r["view"],int(r["label"]),float(v["inlier_mean_ratio"]))
                             for r,v in zip(frame,ratios,strict=True)]
        for start,end in WINDOWS:
            chunk = seq[start:end]
            assert list(map(lambda r:int(r["frame_index"]),chunk)) == list(range(start,end))
            for view,kind in sorted({(r["view"],r["anomaly_class"]) for r in chunk}):
                selected = [r for r in chunk if r["view"]==view and r["anomaly_class"]==kind]
                ids = [int(r["frame_index"]) for r in selected]
                masks = np.array([_read_mask_area(PROJECT_ROOT/r["mask_path"]) for r in selected])
                assert np.allclose(masks,[float(r["mask_area_fraction"]) for r in selected],rtol=0,atol=5.1e-9)
                result = dict(seed=seed,start=start,end_exclusive=end,n=len(ids),view=view,defect_type=kind,
                              p0_views=",".join(covered),missing=int(view not in covered),
                              mask_median=np.median(masks),mask_mean=masks.mean(),mask_min=masks.min(),mask_max=masks.max(),
                              C_median=np.median([aligned["C"][i][3] for i in ids]))
                for flow in ("A","B1"):
                    matched = [(i,v) for i,w,label,v in aligned[flow] if w==view and label==0]
                    result[flow+"_normal_n"]=len(matched)
                    result[flow+"_normal_median"]=np.median([v for i,v in matched])
                    local = [v for i,v in matched if start<=i<end]
                    result[flow+"_local_n"] = len(local)
                    result[flow+"_local_median"] = np.median(local) if local else float("nan")
                details.append(result)
    save("pcb_same_view.csv",details)


if __name__ == "__main__":
    main()
