"""Paired estimands, Pareto coordinates, area stress curves, and synchronized timings."""
from collections import defaultdict
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from build_step2_streams import ROOT,OUT,PAIR,BUCKETS,WINDOWS
from eval_step2 import ALL,D_METHODS,BASE,TIMED,EMA
from eval_realiad_flows import DEFAULT_CATEGORIES,DEFAULT_SEEDS,PROJECT_ROOT,_read_csv,_save_summary
from summarize_ours_v2 import score_metrics


def save(name,rows):
    _save_summary(OUT/f"{name}.csv",rows,list(rows[0]))


def avg(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return [{**dict(zip(keys,key)),**{k:np.mean([r[k] for r in vals]) for k in fields}}
            for key,vals in groups.items()]


def history(flow,method,cat,seed):
    root=PROJECT_ROOT/"results"
    if method==BASE:
        root=root/"ours_v2/gamma_0.95"
    return root/f"stream_{flow}/logs"/f"{method}__{cat}__seed{seed}.csv"


def log(flow,method,cat,seed):
    path=OUT/"logs"/flow/f"{method}__{cat}__seed{seed}.csv"
    rows=_read_csv(path if path.exists() else history(flow,method,cat,seed))
    assert [int(r["frame_id"]) for r in rows]==list(range(400 if flow in BUCKETS else 1200))
    y=np.array([int(r["label"]) for r in rows])
    s=np.array([float(r["score"]) for r in rows])
    assert np.isfinite(s).all()
    if method==BASE and flow in ("B2","C"):
        assert all(a["score"]==b["score"] for a,b in zip(rows,_read_csv(history(flow,method,cat,seed)),strict=True))
    return y,s,rows


def main():
    full,paired,breakdown,timing,construct=[],[],[],[],[]
    for cat in DEFAULT_CATEGORIES:
        for seed in DEFAULT_SEEDS:
            key=dict(category=cat,seed=seed)
            tau=float(_read_csv(history("B2","Static",cat,seed))[0]["tau_0"])
            manifests=[_read_csv(ROOT/flow/cat/f"{seed}.csv") for flow in PAIR]
            x=np.arange(1200)
            removed=((450<=x)&(x<475))|((850<=x)&(x<880))
            changed=np.array([a["image_path"]!=b["image_path"] for a,b in zip(*manifests,strict=True)])
            assert np.array_equal(changed,removed)
            control_y=np.array([int(r["label"]) for r in manifests[1]])
            assert (control_y[removed]==0).all()
            for j,(lo,hi,fl,fh,views) in enumerate(WINDOWS,1):
                src=manifests[0][lo]
                pos=[i for i,r in enumerate(manifests[0]) if r["role"]==f"follow{j}"]
                assert len(pos)==15 and fl<=min(pos)<=max(pos)<fh and len(set(np.diff(pos)))==1
                assert all(manifests[0][i]["view"]==src["view"] and manifests[0][i]["anomaly_class"]==src["anomaly_class"]
                           for i in [*range(lo,hi),*pos])
                construct.append(dict(**key,window=j,view=src["view"],defect_type=src["anomaly_class"],
                    pool=int(src["pool_n"]),with_replacement=int(src["with_replacement"]),
                    follow_first=pos[0],stride=pos[1]-pos[0],clean_cross_seed=sum(
                    int(r["donor_seed"])!=seed for r in manifests[1][lo:hi])))
            for m in ALL:
                scores={}
                for flow in ("B2","C",*PAIR):
                    y,s,rows=log(flow,m,cat,seed)
                    if flow in PAIR:
                        assert np.array_equal(y,[int(r["label"]) for r in manifests[PAIR.index(flow)]])
                        scores[flow]=s
                    omit=((450<=x)&(x<475))|((750<=x)&(x<780)) if flow=="C" else removed
                    assert np.sum(~omit)==1145
                    stats=score_metrics(y,s,tau,tau)
                    full.append(dict(**key,method=m,flow=flow,auroc=stats["auroc"],
                        outside_auroc=roc_auc_score(y[~omit],s[~omit]),recall_at_5pct_fpr=stats["recall_at_5pct_fpr"],
                        static_fpr=stats["static_fpr"],static_recall=stats["static_recall"]))
                p,c=scores.values()
                assert np.allclose(p[:450],c[:450],atol=1e-6,rtol=0)
                if m in ("Static","FramewiseIN","OfflineOracle"):
                    assert np.array_equal(p[~removed],c[~removed])
                for j,(lo,hi,fl,fh,views) in enumerate(WINDOWS,1):
                    norm=(control_y==0)&(fl<=x)&(x<fh)
                    target=np.array([r["role"]==f"follow{j}" for r in manifests[0]])
                    target_type=manifests[0][lo]["anomaly_class"]
                    scope_target=(fl<=x)&(x<fh)&np.array([r["anomaly_class"]==target_type for r in manifests[0]])
                    after=(control_y==0)&(hi<=x)&(x<hi+35)
                    for scope,t in [("injected15",target),("all_target_type",scope_target)]:
                        mask=t|norm
                        a,b=[roc_auc_score(t[mask],z[mask]) for z in (p,c)]
                        ar,br=[np.mean(z[t]>tau) for z in (p,c)]
                        paired.append(dict(**key,method=m,window=j,scope=scope,target_n=t.sum(),
                            follow_normal_n=norm.sum(),post_normal_n=after.sum(),target_auc=a,clean_auc=b,
                            target_recall=ar,clean_recall=br,delta_auc=a-b,delta_recall=ar-br,
                            normal_score_shift=np.mean(p[after]-c[after])))
            prev=None
            for flow in BUCKETS:
                manifest=_read_csv(ROOT/flow/cat/f"{seed}.csv")
                a=np.array([float(r["mask_area_fraction"]) for r in manifest])
                yy=np.array([int(r["label"]) for r in manifest])
                assert list(map(sum,(yy[:100],yy[100:300],yy[300:315],yy[315:])))==[0,10,15,10]
                assert np.diff(np.flatnonzero(yy[100:300])).min()>=15
                ab=a[:315][yy[:315].astype(bool)]
                bounds={"D1":(0,.05),"D2":(.05,.15),"D3":(.15,.3),"D4":(.3,.5)}[flow]
                assert ((ab>bounds[0])&(ab<bounds[1])).all() and a[315:].max()<.05
                shared=[r["image_path"] for i,r in enumerate(manifest) if not yy[i] or i>=315]
                assert prev is None or prev==shared
                prev=shared
                for m in D_METHODS:
                    y,s,rows=log(flow,m,cat,seed)
                    assert np.array_equal(y,yy)
                    recovery=s[315:]; labels=y[315:]
                    entry=dict(**key,method=m,bucket=flow,area_mean=ab.mean(),isolated_auc=roc_auc_score(y[100:300],s[100:300]),
                        burst_recall=np.mean(s[300:315]>tau),recovery_fpr=np.mean(recovery[labels==0]>tau),
                        recovery_auc=roc_auc_score(labels,recovery))
                    entry.update(theta_314=float(rows[314]["theta_distance_from_299"]) if m==BASE else float("nan"),
                                 theta_399=float(rows[399]["theta_distance_from_299"]) if m==BASE else float("nan"))
                    breakdown.append(entry)
            for m in TIMED:
                r=_read_csv(OUT/"timing/B2"/f"{m}__{cat}__seed{seed}.csv")[50:]
                assert len(r)==1150
                timing.append(dict(**key,method=m,frames=len(r),
                    **{k:np.mean([float(x[k]) for x in r]) for k in ("predict_ms","update_ms")}))
    save("construction",construct)
    for name,rows,keys,fields in [
        ("main",full,["flow","method"],["auroc","outside_auroc","recall_at_5pct_fpr","static_fpr","static_recall"]),
        ("counterfactual",paired,["method","window","scope"],["target_auc","clean_auc","delta_auc","target_recall","clean_recall","delta_recall","normal_score_shift"]),
        ("area",breakdown,["bucket","method"],["area_mean","isolated_auc","burst_recall","recovery_fpr","recovery_auc","theta_314","theta_399"]),
        ("timing",timing,["method"],["predict_ms","update_ms"])]:
        save(name+"_by_run",rows)
        save(name,avg(rows,keys,fields))
    table={(r["flow"],r["method"]):r for r in _read_csv(OUT/"main.csv")}
    scatter=[dict(method=m,B2_auroc=float(table["B2",m]["auroc"]),B2_fpr=float(table["B2",m]["static_fpr"]),
              B2C_outside=float(table["B2C",m]["outside_auroc"])) for m in ALL]
    save("pareto",scatter)
    plot(scatter,avg(breakdown,["bucket","method"],["area_mean","isolated_auc","burst_recall","recovery_fpr","recovery_auc","theta_314","theta_399"]))


def plot(scatter,area):
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for r in scatter:
        m=r["method"]
        ax.scatter(r["B2_auroc"],r["B2C_outside"],label=m,marker="*" if m==BASE else "o",s=90 if m==BASE else 42)
    ax.set(xlabel="B2 AUROC",ylabel="B2 + bursts AUROC (burst frames excluded)")
    ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(1,1));ax.grid(alpha=.2)
    fig.savefig(OUT/"pareto.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,6.2),layout="constrained")
    for ax,(field,title) in zip(axes.flat,[("isolated_auc","Isolated AUROC"),("burst_recall","Burst recall"),
           ("recovery_fpr","Recovery normal FPR"),("recovery_auc","Recovery small-defect AUROC"),
           ("theta_314","Base displacement after burst"),("theta_399","Base displacement at frame 399")]):
        for m in D_METHODS:
            if field.startswith("theta") and m!=BASE:continue
            sel=[r for r in area if r["method"]==m]
            ax.plot([100*r["area_mean"] for r in sel],[r[field] for r in sel],marker="o",label=m)
        ax.set(title=title,xlabel="Mask area (% of image)")
        ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside lower center",ncols=4,fontsize=9)
    fig.savefig(OUT/"breakdown.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
