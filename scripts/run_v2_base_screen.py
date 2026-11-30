"""Batch-one causal screening of spectral and directional variants."""
import argparse
import csv
import json
import time
from contextlib import ExitStack

import torch

from eval_realiad_flows import (
    DEFAULT_CATEGORIES, DEFAULT_FEATURE_ROOTS, DEFAULT_FLOW_ROOTS, DEFAULT_REFERENCE_ROOT, DEFAULT_SEEDS,
    ReferenceFeatureStore, StreamFeatureStore, _load_reference_rows, _physical_gpu_index, _read_csv, _save_summary,
)
from audit_v2_bursts import OUT
from cnsr_net_post.eval_stream import nearest_rank_threshold
from cnsr_net_post.forward_alignment import OursV2Affine

CONFIGS = {
    "1B-1":dict(rank=8), "1B-2":dict(rank=16), "1B-3":dict(beta=1.,ridge=.005),
    "1B-4":dict(beta=1.), "1B-5":dict(beta=1.,ridge=.10), "1B-6":dict(beta=.5),
    "1C-1":dict(direction="linear"), "1C-2":dict(direction="smooth"),
    "constant":dict(direction="constant"),
}


def get_config(name):
    if name == "1C-3":
        return json.loads((OUT/"combination.json").read_text())["parameters"]
    return CONFIGS[name]


@torch.inference_mode()
def run(seed, flows, configs, timed=False, model_class=OursV2Affine):
    _physical_gpu_index("cuda:0", None)
    device = torch.device("cuda:0")
    refs = ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    for flow in flows:
        store = StreamFeatureStore(DEFAULT_FEATURE_ROOTS[flow])
        root = DEFAULT_FLOW_ROOTS[flow]
        locations = _read_csv(store.feature_root / "sequence_feature_index.csv")
        for cat in DEFAULT_CATEGORIES:
            frames = sorted((r for r in locations if r["category"] == cat and int(r["seed"]) == seed),
                            key=lambda r:int(r["frame_index"]))
            if [int(r["frame_index"]) for r in frames] != list(range(1200)):
                raise ValueError("Incomplete stream")
            proto, calib = _load_reference_rows(root/"prototype_reference.csv",root/"cold_start_calibration.csv",cat,seed)
            if (len(proto),len(calib)) != (4,20):
                raise ValueError("Missing references")
            p0 = torch.stack([refs.get(r,device) for r in proto])
            models = {name:model_class(gamma=.95,seed=seed,**cfg) for name,cfg in configs.items()}
            for model in models.values():
                model.init_from_p0(p0)
            fixed = next(iter(models.values()))
            tau = nearest_rank_threshold([fixed.predict(refs.get(r,device))[0] for r in calib])
            writers, paths = {}, {}
            durations = {name:[] for name in models}
            with ExitStack() as stack:
                for name in models:
                    path = OUT/flow/name/f"{cat}__seed{seed}.csv"
                    paths[name] = path
                    path.parent.mkdir(exist_ok=True,parents=True)
                    writer = csv.writer(stack.enter_context(path.with_suffix(".partial").open(
                        "w",newline="",buffering=1)),lineterminator="\n")
                    writer.writerow(["frame_id","label","score","pred","tau_0"])
                    writers[name] = writer
                for i,row in enumerate(frames):
                    f = store.get(row,device)
                    for name,model in models.items():
                        score,_ = model.predict(f)
                        pred = int(score > tau)
                        record = [i,row["label"],score,pred,tau]
                        writers[name].writerow(record)
                        if timed:
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            model.update(f)
                            torch.cuda.synchronize()
                            durations[name].append(1000*(time.perf_counter()-start))
                        else:
                            model.update(f)
            for path in paths.values():
                path.with_suffix(".partial").replace(path)
            if timed:
                rows = [dict(method=k,update_ms=sum(v)/len(v),frames=len(v)) for k,v in durations.items()]
                _save_summary(OUT/"timing"/flow/f"{cat}__seed{seed}.csv",rows,list(rows[0]))
            print(flow,cat,seed,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",required=True,type=int,choices=DEFAULT_SEEDS)
    parser.add_argument("--flows",nargs="+",default=["B2","C"],choices=["A","B1","B2","C"])
    parser.add_argument("--configs",nargs="+",required=True,choices=[*CONFIGS,"1C-3"])
    parser.add_argument("--timed",action="store_true")
    args=parser.parse_args()
    run(args.seed,args.flows,{name:get_config(name) for name in args.configs},args.timed)
