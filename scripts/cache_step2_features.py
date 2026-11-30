"""Encode only the new RGB images; both paired arms share the original B2 feature index."""
import argparse
from build_step2_streams import ROOT,BUCKETS
from eval_realiad_flows import DEFAULT_CATEGORIES,DEFAULT_SEEDS,_read_csv,_save_summary
from cache_realiad_patch_features import build_cache,DEFAULT_CHECKPOINT

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part",choices=["pair","D"],required=True)
    args=p.parse_args()
    rows=[]
    for flow in (["B2C"] if args.part=="pair" else BUCKETS):
        for cat in DEFAULT_CATEGORIES:
            for seed in DEFAULT_SEEDS:
                manifest=ROOT/flow/cat/f"{seed}.csv"
                rows.extend({k:r[k] for k in ("category","seed","frame_index","label","image_path","sample_group")}
                            for r in _read_csv(manifest) if "/realiad_step2/rgb/" in r["image_path"])
    expected=1275 if args.part=="pair" else 1125
    if len({r["image_path"] for r in rows})!=expected:
        raise ValueError("Incomplete unique-image cache manifest")
    index=ROOT/f"encode_{args.part}.csv"
    _save_summary(index,rows,list(rows[0]))
    build_cache(index,DEFAULT_CHECKPOINT,ROOT/("cache_"+args.part),"cuda:0",16,128,None)
