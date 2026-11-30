"""Compare the prespecified screen candidates, including matched post-burst normal scores."""
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from audit_v2_bursts import OUT, logs, save
from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_SEEDS, _read_csv
from run_v2_base_screen import CONFIGS, get_config


def summarize(names):
    summaries, details = [], []
    for name in names:
        combined = {"config":name}
        for flow in ("B2","C"):
            rows = []
            for cat in DEFAULT_CATEGORIES:
                for seed in DEFAULT_SEEDS:
                    ref = logs(flow,"OursV2-Affine",cat,seed)
                    frames = ref if name=="V2" else _read_csv(OUT/flow/name/f"{cat}__seed{seed}.csv")
                    assert len(frames)==1200 and all(
                        r["frame_id"]==str(i)==s["frame_id"] and r["label"]==s["label"]
                        and r["tau_0"]==s["tau_0"] and int(r["pred"])==int(float(r["score"])>float(r["tau_0"]))
                        for i,(r,s) in enumerate(zip(frames,ref,strict=True)))
                    y = np.array([int(r["label"]) for r in ref])
                    s = np.array([float(r["score"]) for r in frames])
                    old = np.array([float(r["score"]) for r in ref])
                    scores = dict(auroc=roc_auc_score(y,s), fpr=np.mean(s[y==0]>float(ref[0]["tau_0"])))
                    if flow=="C":
                        other = logs("B1","OursV2-Affine",cat,seed)
                        ix = [i for i in range(780,816) if y[i]==0 and other[i]["label"]=="0"
                              and ref[i]["image_path"]==other[i]["image_path"]]
                        assert ix and len(ix)==sum(y[780:816]==0)
                        common = np.array([float(other[i]["score"]) for i in ix])
                        scores.update(paired_n=len(ix), score_delta_to_V2=(s[ix]-old[ix]).mean(),
                                      paired_to_B1_V2=(s[ix]-common).mean())
                    rows.append(scores)
                    details.append(dict(config=name,flow=flow,category=cat,seed=seed,**scores))
            combined.update({flow+"_"+k:np.mean([r[k] for r in rows]) for k in rows[0] if k!="paired_n"})
        summaries.append(combined)
    print(*summaries,sep="\n")
    save("screen.csv",summaries)
    for row in details:
        for k in ["paired_n","score_delta_to_V2","paired_to_B1_V2"]:
            row.setdefault(k,"")
    save("screen_by_run.csv",details)
    return summaries


def choose(rows):
    usable = [r for r in rows if r["B2_auroc"] >= .800 and r["B2_fpr"] <= .085]
    if usable:
        return max(usable,key=lambda r:r["C_auroc"])["config"]
    return max(rows,key=lambda r:r["B2_auroc"])["config"]


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--configs", nargs="+",required=True)
    p.add_argument("--combine",action="store_true")
    args=p.parse_args()
    rows=summarize(["V2",*args.configs])
    if args.combine:
        b=choose([r for r in rows if r["config"].startswith("1B-")])
        c=choose([r for r in rows if r["config"] in ("1C-1","1C-2")])
        design=dict(spectral=b,directional=c,parameters={**get_config(b),**get_config(c)})
        (OUT/"combination.json").write_text(json.dumps(design,indent=2)+"\n")
