"""Manifests and RGB stimuli for the matched strong-drift pair and controlled-area streams."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from build_realiad_drift_streams import (_load_official_test_rows, _read_csv, _render_image,
                                          _source_row_fields, _spatial_parameters, _stable_rng)
from build_realiad_fewshot_streams import _read_mask_area
from eval_realiad_flows import DEFAULT_CATEGORIES, DEFAULT_FLOW_ROOTS, DEFAULT_SEEDS, PROJECT_ROOT

ROOT = PROJECT_ROOT / "artifacts/realiad_step2"
OUT = PROJECT_ROOT / "results/realiad_step2"
PAIR = ("B2C","B2C_clean")
BUCKETS = ("D1","D2","D3","D4")
SETTINGS = dict(spatial_degradation_start=400,spatial_amplitude_end=.35,blur_sigma_end=1.2)
WINDOWS = ((450,475,485,775,("C3","C4")), (850,880,890,1180,("C5",)))


def portable(p):
    return str(p.relative_to(PROJECT_ROOT))


def item(seed, cat, i, source, path, role, **extras):
    return dict(seed=seed,category=cat,frame_index=i,label=source["label"],view=source["view"],
                anomaly_class=source["anomaly_class"],sample_group=source["sample_group"],
                image_path=path,source_image_path=source.get("source_image_path") or source["image_path"],
                role=role,**extras)


def write_manifest(flow, cat, seed, rows):
    path=ROOT/flow/cat/f"{seed}.csv"
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temp=path.with_suffix(".csv.partial")
    with temp.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def build_pair(cat, seed, pool):
    groups=defaultdict(list)
    for r in pool:
        if r["label"]:
            groups[r["view"],r["anomaly_class"]].append(r)
    allrows=[r for r in _read_csv(DEFAULT_FLOW_ROOTS["B2"]/"sequences.csv") if r["category"]==cat]
    base=sorted((r for r in allrows if int(r["seed"])==seed),key=lambda r:int(r["frame_index"]))
    peers=defaultdict(list)
    for r in allrows:
        if r["label"]=="0":
            peers[int(r["frame_index"])].append(r)
    outputs=[[item(seed,cat,i,r,r["image_path"],"base",spatial_amplitude=r["spatial_amplitude"],
                   blur_sigma=r["blur_sigma"],base_image_path=r["image_path"]) for i,r in enumerate(base)] for _ in PAIR]
    for j,(lo,hi,fl,fh,views) in enumerate(WINDOWS,1):
        key=min((k for k in groups if k[0] in views),key=lambda k:(-len(groups[k]),k))
        rng=_stable_rng(seed,cat,f"step2-pair-{j}")
        offset,stride=next((start,step) for step in range(20,0,-1)
                           for start in range(fl,min(fl+step,fh-14*step))
                           if all(base[start+i*step]["label"]=="0" for i in range(15)))
        positions=[*range(lo,hi),*(offset+i*stride for i in range(15))]
        sources=sorted(groups[key],key=lambda r:r["image_path"])
        rng.shuffle(sources)
        replacement=len(sources)<len(positions)
        draws=sources[:len(positions)]
        draws+=rng.choices(sources,k=len(positions)-len(draws))
        for i,src in zip(positions,draws,strict=True):
            amp,blur=_spatial_parameters(i,SETTINGS)
            path=ROOT/"rgb"/"B2C"/cat/str(seed)/f"{i}.jpg"
            _render_image(PROJECT_ROOT/src["image_path"],path,spatial_amplitude=amp,blur_sigma=blur)
            r=item(seed,cat,i,src,portable(path),f"{'burst' if i<hi else 'follow'}{j}",
                   spatial_amplitude=amp,blur_sigma=blur,mask_path=src["mask_path"],base_image_path=base[i]["image_path"],
                   pool_n=len(sources),with_replacement=int(replacement),follow_stride=stride)
            outputs[0][i]=r
            if i>=hi:
                outputs[1][i]=r.copy()
            else:
                original=base[i]
                donor=original if original["label"]=="0" else min(peers[i],key=lambda p:(p["view"]!=original["view"],p["seed"]))
                outputs[1][i]=item(seed,cat,i,donor,donor["image_path"],f"clean{j}",spatial_amplitude=amp,
                                   blur_sigma=blur,donor_seed=donor["seed"],base_image_path=original["image_path"])
    assert sum(a["image_path"]!=b["image_path"] for a,b in zip(*outputs))==55
    for flow,rows in zip(PAIR,outputs):
        write_manifest(flow,cat,seed,rows)


def paste(bg, src, target, rng, path):
    with Image.open(PROJECT_ROOT/bg["image_path"]) as im:
        image=im.convert("RGB")
    with Image.open(PROJECT_ROOT/src["mask_path"]) as im:
        mask=im.convert("L").point(lambda x:255 if x else 0)
    box=mask.getbbox()
    mask=mask.crop(box)
    with Image.open(PROJECT_ROOT/src["image_path"]) as im:
        patch=im.convert("RGB").crop(box)
    w,h=image.size
    area=np.count_nonzero(np.asarray(mask))
    # Fit one to four undistorted copies in disjoint rectangular cells.
    layouts=[(1,1),(2,1),(1,2),(2,2),(3,1),(1,3),(4,1),(1,4)]
    rng.shuffle(layouts)
    for nx,ny in layouts:
        scale=math.sqrt(target*w*h/(area*nx*ny))
        size=(max(1,round(mask.width*scale)),max(1,round(mask.height*scale)))
        if size[0]<=w//nx and size[1]<=h//ny:
            break
    else:
        return None
    stencil=mask.resize(size,Image.Resampling.NEAREST)
    rgb=patch.resize(size,Image.Resampling.BICUBIC)
    union=Image.new("L",(w,h))
    locations=[]
    for iy in range(ny):
        for ix in range(nx):
            x=rng.randint(ix*w//nx,(ix+1)*w//nx-size[0])
            y=rng.randint(iy*h//ny,(iy+1)*h//ny-size[1])
            image.paste(rgb,(x,y),stencil)
            union.paste(stencil,(x,y))
            locations.append([x,y])
    fraction=np.count_nonzero(np.asarray(union))/(w*h)
    if abs(fraction-target)>.012:
        return None
    path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path,quality=95)
    mp=path.with_suffix(".png")
    union.save(mp)
    return dict(mask_path=portable(mp),mask_area_fraction=fraction,donor_mask=src["mask_path"],
                background=bg["image_path"],placements=json.dumps(locations),patch_size=json.dumps(size))


def build_d(cat,seed,pool):
    # Use official undistorted test images already encoded for A as common normals and small defects.
    cached={r["image_path"] for r in _read_csv(DEFAULT_FLOW_ROOTS["A"]/"sequences.csv") if r["category"]==cat}
    normals=[r for r in pool if not r["label"] and r["image_path"] in cached]
    defects=[r for r in pool if r["label"] and r["image_path"] in cached]
    rng=_stable_rng(seed,cat,"step2-D-schedule")
    rng.shuffle(defects)
    small=[]
    for r in defects:
        fraction=_read_mask_area(r["absolute_mask_path"])
        if 0<fraction<.05:
            small.append(dict(r,mask_area_fraction=fraction))
        if len(small)==35:
            break
    if len(small)!=35:
        raise ValueError("Insufficient small defects")
    backgrounds=rng.sample(normals,400)
    isolated=[105+19*j for j in range(10)]
    recovery=[318+8*j for j in range(10)]
    selected={i:r for i,r in zip([*isolated,*range(300,315),*recovery],small,strict=True)}
    donors=defaultdict(list)
    for r in pool:
        if r["label"]:
            donors[r["view"]].append(r)
    for bucket,target in zip(BUCKETS,(0,.10,.22,.40)):
        draw=_stable_rng(seed,cat,bucket)
        rows=[]
        for i,bg in enumerate(backgrounds):
            role="warmup" if i<100 else "isolated" if i<300 else "burst" if i<315 else "recovery"
            source=selected.get(i,bg)
            path=source["image_path"]
            extras=dict(mask_path=source["mask_path"],mask_area_fraction=source.get("mask_area_fraction",0))
            if target and i in selected and i<315:
                filename=ROOT/"rgb"/bucket/cat/str(seed)/f"{i}.jpg"
                for src in draw.sample(donors[bg["view"]],len(donors[bg["view"]])):
                    result=paste(bg,src,target,draw,filename)
                    if result:
                        extras=result
                        source,path=src,portable(filename)
                        break
                else:
                    raise ValueError(f"No suitable donor {cat}/{seed}/{bucket}/{i}")
            rows.append(item(seed,cat,i,source,path,role,**extras))
        write_manifest(bucket,cat,seed,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--category",required=True,choices=DEFAULT_CATEGORIES)
    p.add_argument("--part",choices=["pair","D"],required=True)
    a=p.parse_args()
    pool=_load_official_test_rows(a.category)
    for seed in DEFAULT_SEEDS:
        (build_pair if a.part=="pair" else build_d)(a.category,seed,pool)
        print(a.part,a.category,seed,flush=True)
