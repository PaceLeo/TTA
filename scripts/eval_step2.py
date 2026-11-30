"""Evaluate paired streams using cached features and the original predict-then-update order."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import time
import torch

from build_step2_streams import ROOT,OUT,PAIR,BUCKETS
from eval_realiad_flows import (
    DEFAULT_CATEGORIES,DEFAULT_SEEDS,DEFAULT_FEATURE_ROOTS,DEFAULT_FLOW_ROOTS,DEFAULT_REFERENCE_ROOT,
    ReferenceFeatureStore,StreamFeatureStore,_oracle_features,_load_reference_rows,_read_csv,_physical_gpu_index,
)
from cnsr_net_post.baselines import Static, FramewiseIN, FeatureEMA, OfflineOracle, CausalTPA
from cnsr_net_post.forward_alignment import OursV2Affine
from cnsr_net_post.eval_stream import nearest_rank_threshold

BASE="OursV2-Affine"
EMA={"FeatureEMA":(.50,.05),"EMA-Admit85-Slow":(.85,.05),"EMA-Mid":(.75,.10),"EMA-Fast":(.85,.15),"EMA-Agg":(.95,.20)}
ALL=["Static","FramewiseIN",BASE,"OfflineOracle",*EMA]
D_METHODS=["FramewiseIN","FeatureEMA","EMA-Fast",BASE]
TIMED=["Static","CausalTPA","FeatureEMA",BASE]


def model_for(method,oracle,ordered_sum=True):
    if method in EMA:
        admit,alpha=EMA[method]
        return FeatureEMA(alpha=alpha,admit=admit,ordered_sum=ordered_sum)
    if method=="OfflineOracle":
        return OfflineOracle(oracle)
    return {"Static":Static,"FramewiseIN":FramewiseIN,BASE:OursV2Affine,"CausalTPA":CausalTPA}[method]()


class Features:
    def __init__(self,flow):
        self.flow=flow
        if flow in ("B2","C"):
            self.store=StreamFeatureStore(DEFAULT_FEATURE_ROOTS[flow])
            self.index=_read_csv(DEFAULT_FEATURE_ROOTS[flow]/"sequence_feature_index.csv")
            return
        self.store=StreamFeatureStore(ROOT)
        base="B2" if flow in PAIR else "A"
        paths=[DEFAULT_FEATURE_ROOTS[base],ROOT/("cache_pair" if flow in PAIR else "cache_D")]
        self.lookup={}
        for root in paths:
            for r in _read_csv(root/"feature_index.csv"):
                self.lookup[r["image_path"]]={**r,"feature_shard":str(root/r["feature_shard"])}

    def rows(self,cat,seed):
        if self.flow in ("B2","C"):
            return sorted((r for r in self.index if r["category"]==cat and int(r["seed"])==seed),
                          key=lambda r:int(r["frame_index"]))
        return [{**r,**{k:self.lookup[r["image_path"]][k] for k in ("feature_shard","row_in_shard")}}
                for r in _read_csv(ROOT/self.flow/cat/f"{seed}.csv")]


@torch.inference_mode()
def evaluate(flows,seeds,timing,ema_only):
    _physical_gpu_index("cuda:0",None)
    device=torch.device("cuda:0")
    refs=ReferenceFeatureStore(DEFAULT_REFERENCE_ROOT)
    for flow in flows:
        features=Features(flow)
        for cat in DEFAULT_CATEGORIES:
            for seed in seeds:
                rows=features.rows(cat,seed)
                root=DEFAULT_FLOW_ROOTS["A"]
                proto,calib=_load_reference_rows(root/"prototype_reference.csv",root/"cold_start_calibration.csv",cat,seed)
                p0=torch.stack([refs.get(r,device) for r in proto])
                fixed=Static()
                fixed.init_from_p0(p0)
                tau=nearest_rank_threshold([fixed.predict(refs.get(r,device))[0] for r in calib])
                if timing:
                    methods=TIMED
                elif flow in PAIR:
                    methods=ALL
                elif flow in BUCKETS:
                    methods=D_METHODS
                else:
                    methods=[BASE,*EMA]
                if ema_only:
                    methods=[m for m in methods if m in EMA]
                oracle=None
                if "OfflineOracle" in methods:
                    # Same normal bank in both arms. Exclude the 55 intervention slots.
                    common=[r for r in rows if not (450<=int(r["frame_index"])<475 or 850<=int(r["frame_index"])<880)]
                    oracle=_oracle_features(common,features.store,device,seed)
                models={m:model_for(m,oracle,ordered_sum=not timing) for m in methods}
                for model in models.values():
                    model.init_from_p0(p0)
                out=OUT/("timing" if timing else "logs")/flow
                out.mkdir(exist_ok=True,parents=True)
                paths={m:out/f"{m}__{cat}__seed{seed}.csv" for m in models}
                with ExitStack() as stack:
                    writers={}
                    for m,path in paths.items():
                        writer=csv.writer(stack.enter_context(path.with_suffix(".partial").open("w",newline="")))
                        fields=["frame_id","label","score","pred","tau_0"]
                        if m==BASE:
                            fields+=["bias_norm_post","basis_norm_post"]
                        if flow in BUCKETS and m==BASE:
                            fields+=["theta_distance_from_299"]
                        if timing:
                            fields+=["predict_ms","update_ms"]
                        writer.writerow(fields)
                        writers[m]=writer
                    for i,r in enumerate(rows):
                        f=features.store.get(r,device)
                        for m,model in models.items():
                            if timing:
                                torch.cuda.synchronize()
                                start=time.perf_counter_ns()
                            score,_=model.predict(f)
                            pred=int(score>tau)
                            record=[i,r["label"],score,pred,tau]
                            if timing:
                                torch.cuda.synchronize()
                                middle=time.perf_counter_ns()
                            model.update(f)
                            if timing:
                                torch.cuda.synchronize()
                                end=time.perf_counter_ns()
                            if m==BASE:
                                record.extend(model.last_diagnostics.values())
                                if flow in BUCKETS:
                                    if i==299:
                                        at299=model.coef.clone()
                                    record.append((model.coef-at299).norm().item() if i>=299 else "")
                            if timing:
                                record.extend([(middle-start)/1e6,(end-middle)/1e6])
                            writers[m].writerow(record)
                for path in paths.values():
                    path.with_suffix(".partial").replace(path)
                print(flow,cat,seed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--flows",nargs="+",required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=DEFAULT_SEEDS)
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--ema-only",action="store_true")
    args=parser.parse_args()
    evaluate(args.flows,args.seeds,args.timing,args.ema_only)
