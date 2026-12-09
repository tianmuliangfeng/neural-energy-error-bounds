"""Compute descriptive size/steepness slopes and matched regularization effects."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import json
from math import log
from pathlib import Path
from statistics import mean

from full_certify import HERE, inputs, protocol_key, write_atomic
from train import configurations, name


def slope(rows):
    points=[(log(s),log(n)) for s,n in rows if s>0 and n>0]
    if len(points)<3:
        return None
    x,y=zip(*points)
    cx,cy=mean(x),mean(y)
    den=sum((v-cx)**2 for v in x)
    return sum((a-cx)*(b-cy) for a,b in points)/den if den>1e-15 else None


def interpret(data):
    groups=defaultdict(list)
    pairs=defaultdict(dict)
    for job,row in data:
        fields=(job["problem"],job["coordinate"],job["depth"],job["seed"])
        groups[(*fields,job["penalty"])].append((job,row))
        pairs[(*fields,job["width"])][job["penalty"]]=row
    fits=[]
    for key,g in sorted(groups.items()):
        hits=[(r["field"]["max_first_row_l2_diagnostic"],r["trace"]["checkpoints"][-1]["cells"])
              for _,r in g if r["trace"]["checkpoints"][-1]["hit"]]
        fits.append(dict(group=list(key),width_trials=len(g),tightest_hits=len(hits),
                         conditional_log_cells_log_first_norm_slope=slope(hits)))
    matches=[]
    for k,p in sorted(pairs.items()):
        if set(p)!={0,0.0001}:
            continue
        base,reg=p[0],p[0.0001]
        a,b=base["trace"]["checkpoints"][-1],reg["trace"]["checkpoints"][-1]
        lo=F(b["lower"])-F(a["upper"])
        hi=F(b["upper"])-F(a["lower"])
        both=a["hit"] and b["hit"]
        matches.append(dict(group=list(k),regularized_minus_base_error_sq_lower=str(lo),
                            regularized_minus_base_error_sq_upper=str(hi),
                            error_order="regularized_lower" if hi<0 else "regularized_higher" if lo>0 else "unresolved",
                            base_tightest_hit=a["hit"],regularized_tightest_hit=b["hit"],
                            first_norm_base=base["field"]["max_first_row_l2_diagnostic"],
                            first_norm_regularized=reg["field"]["max_first_row_l2_diagnostic"],
                            time_ratio_matched_width=b["seconds"]/a["seconds"] if both and a["seconds"]>0 else None,
                            panel_ratio_matched_width=b["cells"]/a["cells"] if both else None))
    return dict(slopes=fits,matched_regularization=matches)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--receipts",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.pilot:
        manifest=json.loads((HERE/"cpu_probe"/"timing.json").read_text(encoding="utf-8"))
        grid=json.loads((HERE/"pilot"/"probe_grid.json").read_text(encoding="utf-8"))
        data=[]
        for source,r in zip(manifest["records"],grid["runs"],strict=True):
            assert source["sha256"]==r["sha256"]
            data.append((source["job"],dict(trace=r["trace"],field=dict(
                max_first_row_l2_diagnostic=source["max_first_row_l2"]))))
    else:
        args.weight=None
        paths=inputs(args)
        jobs={name(j):j for j in configurations(True)}
        if args.receipts is None:
            p.error("--receipts required for full-grid reports")
        data=[]
        for job in paths:
            r=json.loads((args.receipts/job/"widths.json").read_text(encoding="utf-8"))
            assert r["protocol_key"]==protocol_key()
            data.append((jobs[job],r))
    results=interpret(data)
    results["interpretation"]="Least-squares log-log slopes use only attained 1e-4 checkpoints, with at least three hits. Width varies within each group. Point counts are small and timeouts censor the outcomes. Regularization pairs use the same PDE, coordinate, architecture and seed; physical-functional differences give rigorous error ordering. Times are compared only at jointly attained width. These summaries cannot establish a universal scaling law or a bound from first-layer regularization."
    if args.check:
        assert json.loads(args.output.read_text(encoding="utf-8")) == results
    else:
        write_atomic(args.output,results)
    print(len(data),"weights,",len(results["slopes"]),"groups,",len(results["matched_regularization"]),"regularization pairs")


if __name__=="__main__":
    main()
