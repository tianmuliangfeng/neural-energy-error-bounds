"""Post-decision physical-load cross-checks and work comparison for A and B."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as Q
import json
from pathlib import Path

from full_assess import (PLAN, ROUTES, TOL, audit_receipt, csv_bytes, digest,
                         freeze_output, load, need, ranking, trial)


def analyze(a_dir,b_dir):
    a=load(a_dir/"lock.json"); b=load(b_dir/"lock.json")
    need(a["input_hashes"]==b["inputs"]["pool_manifests"],"A/B training lock or candidate manifest differs")
    pdes,summary=[],[]
    physical={}
    reference=trial.FLAT/"completion/evidence/fourier_audit.csv"
    with reference.open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            lower,upper=Q(r["true_C_lower"]),Q(r["true_C_upper"])
            if r["case"] in physical:
                need(physical[r["case"]]==(lower,upper),"Ambiguous physical PDE energy")
            physical[r["case"]]=lower,upper
    b_summary=load(b_dir/"results.json")
    for p,ids in a["groups"].items():
        cl,cu=physical[trial.PILOT[p]]
        A={route:audit_receipt(a_dir,a,1,p,route)["rows"] for route in ROUTES}
        for j,i in enumerate(ids):
            path=b_dir/"strict"/(i+".json")
            need(digest(path)==b_summary["receipts"]["strict"][i],"B raw receipt hash changed")
            raw=load(path)
            intervals=ranking.unpack(raw,a["weights"][i])
            fl,fu=intervals[-1]
            lo,hi=max(Q(0),fl+cl),fu+cu
            need(lo<=hi,"Negative independent error enclosure")
            for route in ROUTES:
                if route!="gauss":
                    v=A[route][j]
                    need(max(lo,Q(v["lower_sq"]))<=min(hi,Q(v["upper_sq"])),f"Independent contradiction {p} {i} {route}")
            shared=A["shared"][j]; g=A["gauss"][j]["decision"]
            w=Q(shared["base_upper_sq"])-Q(shared["base_lower_sq"])
            classification="indeterminate"
            if hi < 4*w/3:
                classification="below_ratio_sufficient_band"
            elif lo >= 4*w/3 and hi <= TOL**2-w:
                classification="guaranteed_accept"
                need(shared["base_decision"]=="certified",i)
            elif lo > TOL**2+w:
                classification="guaranteed_reject"
                need(shared["base_decision"]=="above_tolerance",i)
            elif lo > TOL**2-w and hi <= TOL**2+w:
                classification="near_tolerance"
            actual="above" if lo>TOL**2 else "within" if hi<=TOL**2 else "not_separated"
            heuristic=("unresolved" if actual=="not_separated" else "agreement" if
                       ((g=="accept")==(actual=="within")) else "false_"+g)
            pdes.append(dict(problem=p,candidate=i,F_physical_lower=str(fl),F_physical_upper=str(fu),
                C_physical_lower=str(cl),C_physical_upper=str(cu),posthoc_lower_sq=str(lo),posthoc_upper_sq=str(hi),
                E_over_epsilon_low=float(lo/TOL**2)**0.5,E_over_epsilon_high=float(hi/TOL**2)**0.5,
                base_total_sq_width=str(w),sufficient_band=classification,base_decision=shared["base_decision"],
                full_assessment=shared["decision"],independent_absolute=actual,heuristic_agreement=heuristic))
        for route in ("adaptive","shared","distance"):
            costs=[audit_receipt(a_dir,a,r,p,route)["total_seconds"] for r in range(1,a["rounds"]+1)]
            for stage,target in enumerate(ranking.WIDTHS):
                b_sec=sum(load(b_dir/"strict"/(i+".json"))["checkpoints"][stage]["elapsed_seconds"] for i in ids)
                summary.append(dict(problem=p,weights=len(ids),absolute_route=route,target=target,
                    abs_seconds_by_round="|".join(map(str,costs)),rank_checkpoint_seconds_sum=b_sec,
                    ranking_workers=b["workers"]))
    return pdes, summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment",type=Path,required=True)
    parser.add_argument("--ranking",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    rows,table=analyze(args.assessment,args.ranking)
    if args.write:
        args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("physical_band_check",rows),("cost_context",table)):
        freeze_output(args.out/(name+".csv"),csv_bytes(data),args.write)
    print(len(rows),"physical-energy comparisons;",dict(Counter(r["heuristic_agreement"] for r in rows)))


if __name__=="__main__":
    main()
