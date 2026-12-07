"""Validate every raw checkpoint and generate case-level and paired tables."""
import argparse
import csv
from datetime import datetime
from fractions import Fraction as F
import json
from pathlib import Path
from statistics import median

from bench import REFERENCE, LOCK, validate, verify
from design import HERE, METHODS, TARGETS, cases, digest, schedule, save


def csvfile(path, rows):
    with path.open("w",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archived_functionals():
    refs={}
    for row in csv.DictReader(REFERENCE.open(encoding="utf-8")):
        if row["engine"]!="new":
            continue
        name=row["case"]+"_"+row["coordinate"]
        model=json.loads(cases()[name].read_bytes())
        pad=F(0)
        if model["load"]=="reciprocal":
            # f6 error <= 1/|T7(-2)| uniformly; both bubbles <= 1/4.
            m=abs(F(model["b3"]))+sum(abs(F(c)) for c in model["w3"])
            pad=m/(8*5042)
        refs[name]=(F(row["F_lower"])-pad,F(row["F_upper"])+pad)
    assert len(refs)==24
    return refs


def audit(folder, output):
    locked=verify()
    refs=archived_functionals()
    checks, summary, pairs, repeats=[],[],[],[]
    obs={}
    common=dict(refs)
    last_end=None
    hashes={}
    for r,key,method in schedule():
        path=folder/f"r{r}_{key}_{method}.json"
        raw=json.loads(path.read_bytes())
        assert (r,key,method)==(raw["round"],raw["case"],raw["method"])
        assert raw["lock_sha256"]==digest(LOCK) and raw["weight_sha256"]==digest(cases()[key])
        start,end=map(datetime.fromisoformat,[raw["started_utc"],raw["ended_utc"]])
        assert start>=datetime.fromisoformat(locked["locked_utc"]) and end>=start
        assert last_end is None or last_end<=start, "Sweeps must run serially in registered order"
        last_end=end
        validate(raw["rows"])
        hashes[path.name]=digest(path)
        prev=(0,0,0,0.)
        for row in raw["rows"]:
            lo,hi=F(row["lower"]),F(row["upper"])
            width=hi-lo
            assert width==F(row["width"])
            leaves,boxes,pts=row["cells"],row["box_evals"],row["point_evals"]
            assert (boxes==2*leaves-2 and pts==36*row["quadrature_panels"]
                    if method=="hermite" else pts==0 and (leaves-2)%3==0 and boxes==2+4*((leaves-2)//3))
            assert all(a<=b for a,b in zip(prev,(leaves,boxes,pts,row["elapsed_seconds"])))
            prev=leaves,boxes,pts,row["elapsed_seconds"]
            if key in common:
                a,b=common[key]
                common[key]=max(a,lo),min(b,hi)
            else:
                common[key]=lo,hi
            assert common[key][0]<=common[key][1],f"Disjoint strict intervals: {key}"
            cohort="stress" if "__" in key else "trained"
            item=dict(round=r,cohort=cohort,case=key,method=method,target=row["target"],
                      status=row["status"],lower=str(lo),upper=str(hi),width=str(width),
                      width_display=float(width),active_leaves=leaves,
                      enclosure_leaves=row.get("certificate_cells",leaves),
                      interval_box_evals=boxes,point_evals=pts,checkpoint_seconds=row["elapsed_seconds"],
                      enclosure_seconds=row.get("certificate_seconds",row["elapsed_seconds"]),
                      native_seconds=row.get("kernel_seconds",""),import_seconds=raw["import_seconds"],
                      cold_whole_sweep_seconds=raw["cold_sweep_seconds"])
            checks.append(item)
            obs[r,key,method,row["target"]]=item
    expected={f"r{r}_{k}_{m}.json" for r,k,m in schedule()}
    assert expected=={p.name for p in folder.glob("*.json")}
    for key in cases():
        for target in TARGETS:
            a,b=(obs[1,key,m,target] for m in METHODS)
            matched=a["status"]==b["status"]=="reached"
            pairs.append(dict(case=key,cohort=a["cohort"],target=target,matched=matched,
                grundler_status=a["status"],hermite_status=b["status"],
                grundler_end_width=a["width_display"],hermite_end_width=b["width_display"],
                grundler_boxes=a["interval_box_evals"],grundler_points=a["point_evals"],
                hermite_boxes=b["interval_box_evals"],hermite_points=b["point_evals"],
                grundler_seconds=a["checkpoint_seconds"],hermite_seconds=b["checkpoint_seconds"],
                matched_time_ratio_G_over_H=a["checkpoint_seconds"]/b["checkpoint_seconds"] if matched else ""))
            for m in METHODS:
                times=[obs[r,key,m,target]["checkpoint_seconds"] for r in (1,2,3) if (r,key,m,target) in obs]
                if len(times)==3:
                    states=[obs[r,key,m,target]["status"] for r in (1,2,3)]
                    repeats.append(dict(case=key,target=target,method=m,reached_rounds=states.count("reached"),
                                        statuses="|".join(states),min_seconds=min(times),median_seconds=median(times),
                                        max_seconds=max(times)))
    for cohort in ("trained","stress"):
        for target in TARGETS:
            subset=[p for p in pairs if p["cohort"]==cohort and p["target"]==target]
            both=[p for p in subset if p["matched"]]
            fields=["grundler_boxes","hermite_boxes","hermite_points","grundler_seconds",
                    "hermite_seconds","matched_time_ratio_G_over_H"]
            summary.append(dict(cohort=cohort,target=target,weights=len(subset),
                grundler_hits=sum(p["grundler_status"]=="reached" for p in subset),
                hermite_hits=sum(p["hermite_status"]=="reached" for p in subset),
                matched=len(both),**{"med_"+s:median(p[s] for p in both) if both else "" for s in fields}))
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in [("checkpoints",checks),("paired",pairs),("summary",summary),("timing_repeats",repeats)]:
        csvfile(output/(name+".csv"),rows)
    save(output/"audit.json",dict(lock_sha256=digest(LOCK),sweeps=len(hashes),checkpoint_rows=len(checks),
        registered_trained_archive_overlaps=len(refs),common_intersection={k:list(map(str,v)) for k,v in common.items()},
        receipt_sha256=hashes))
    for row in summary:
        print(row)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in",dest="folder",type=Path,default=HERE/"observations")
    p.add_argument("--out",type=Path,default=HERE/"results")
    a=p.parse_args()
    audit(a.folder,a.out)
