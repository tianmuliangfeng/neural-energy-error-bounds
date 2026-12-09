"""Run cold, serial, rotated assessments of an immutable A/B candidate pool."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
import io
import json
from math import fsum
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path[:0] = [str(V2), str(HERE.parent/"ranking")]
from baseline import ARCHIVES
from hardware import environment
import pool as ranking
import trial
from completion_cert import decode, record
from completion_fem import get_witness
from phase5_certify import decision, root_text
from distance import Reference

PLAN = json.loads((HERE/"full_protocol.json").read_bytes())
ROUTES = PLAN["route_order"]
TOL, TARGET = trial.TOL, trial.TARGET
load = ranking.load
digest = ranking.digest
need = ranking.need


def select(folder, smoke_limit):
    rows, order = ranking.inputs(folder)
    manifest = load(folder/"candidates.json")
    need(manifest["mode"] == ("pilot" if smoke_limit else "full"),
         "Smoke runs require a pilot manifest and full runs require a full manifest")
    groups = {}
    for key in load(folder/"pool.json"):
        ids = [i for i in order if rows[i]["problem"] == key]
        groups[key] = ids[:smoke_limit] if smoke_limit else ids
    return rows, groups


def make_lock(folder, groups, rows, args):
    files = [Path(__file__), HERE/"trial.py", HERE/"distance.py", HERE/"full_protocol.json",
             HERE.parent/"ranking/pool.py", V2/"baseline.py", V2/"hardware.py"]
    rounds = 1 if args.smoke_limit else PLAN["rounds"]
    schedule = []
    for rnd in range(1,rounds+1):
        for j,p in enumerate(groups):
            offset=(rnd-1+j)%len(ROUTES)
            schedule.extend([rnd,p,r] for r in ROUTES[offset:]+ROUTES[:offset])
    return dict(study=PLAN, rounds=rounds, schedule=schedule, smoke_limit=args.smoke_limit,
                enrich=not args.base_only, groups=groups,
                weights={i:rows[i]["sha256"] for group in groups.values() for i in group},
                source_hashes={p.relative_to(V2).as_posix():digest(p) for p in files},
                input_hashes={p:digest(folder/p) for p in ("registration/lock.json","pool.json","candidates.json")},
                baseline_archive_hashes=ARCHIVES)


def reach(model, target, cap):
    data=model.current()
    while data["dual_energy"]-data["primal_score"]>target and model.refine(cap):
        data=model.current()
    return data


def witnesses(snapshot, target, role, start, index):
    return dict(**trial.portable_ref(snapshot), before_network=index, role=role,
                target_gap=target, reached=snapshot["dual_energy"]-snapshot["primal_score"]<=target,
                primal_dofs=snapshot["primal_dofs"],flux_dofs=snapshot["flux_dofs"],seconds=perf_counter()-start)


def shared_route(paths, enrich):
    trial.reset()
    start=perf_counter()
    a,k,load_name,*_=decode(paths[0])
    degree=0 if load_name=="constant" else 8
    model=get_witness(a,k,load_name,degree)
    base=reach(model,TARGET,trial.DEGREE_CAP)
    builds=[witnesses(base,TARGET,"base",start,0)]
    extrasnapshot=None
    out=[]
    for index,path in enumerate(paths):
        t=perf_counter()
        check=json.loads(path.read_bytes())
        need((Q(check["interface"]),Q(check["kappa"]),check["load"])==(a,k,load_name),"Mixed PDEs")
        row=trial.fixed_result(path,base)
        row["base_decision"]=row["decision"]
        row["base_lower_sq"],row["base_upper_sq"]=row["lower_sq"],row["upper_sq"]
        row["base_seconds"]=perf_counter()-t
        row["enrichment_seconds"]=0.
        if enrich and row["decision"]=="undecided":
            extra_start=perf_counter()
            if extrasnapshot is None:
                extrasnapshot=reach(model,TARGET/16,12)
                builds.append(witnesses(extrasnapshot,TARGET/16,"enriched",extra_start,index))
            s=extrasnapshot
            refined=record(row["F_lower"],row["F_upper"],s["primal_score"],s["dual_energy"],s["oscillation"],70,TOL)
            row["enriched_lower_sq"],row["enriched_upper_sq"]=refined["lower_sq"],refined["upper_sq"]
            row["lower_sq"]=max(row["lower_sq"],refined["lower_sq"])
            row["upper_sq"]=min(row["upper_sq"],refined["upper_sq"])
            row["decision"]=decision(row["lower_sq"],row["upper_sq"],TOL)
            row["enrichment_seconds"]=perf_counter()-extra_start
            row["D"]=root_text(row["lower_sq"],upward=False)
            row["U"]=root_text(row["upper_sq"],upward=True)
            row["ratio_proven"]=row["upper_sq"]<=4*row["lower_sq"]
        row.update(weight=path.name,seconds=perf_counter()-t,prefix_seconds=perf_counter()-start)
        out.append(row)
    return dict(rows=out,builds=builds,total_seconds=perf_counter()-start)


def reference_route(route,paths):
    trial.reset()
    start=perf_counter()
    a,k,load_name,*_=decode(paths[0])
    ref=Reference(a,k,load_name,TOL)
    info=ref.solve
    builds=[dict(role="reference",before_network=0,eta=ref.eta,seconds=perf_counter()-start,
                **{k:info[k] for k in ("field","degrees","upper_sq","target_sq","decision","primal_dofs","flux_dofs")})]
    rows=[]
    for path in paths:
        t=perf_counter()
        aa,kk,ff,net,coord,sha=decode(path)
        need((aa,kk,ff)==(a,k,load_name),"Mixed reference PDEs")
        data=ref.assess(net,coord,TARGET,trial.CAP,TOL) if route=="distance" else ref.gauss16(net,coord,TOL)
        data.update(weight=path.name,weights_sha256=sha,seconds=perf_counter()-t,prefix_seconds=perf_counter()-start)
        rows.append(data)
    return dict(rows=rows,builds=builds,total_seconds=perf_counter()-start)


def worker(route,folder,p,lock):
    rows=load(folder/"candidates.json")["candidates"]
    paths=[folder/rows[i]["path"] for i in lock["groups"][p]]
    if route=="shared":
        outcome=shared_route(paths,lock["enrich"])
    elif route in ("distance","gauss"):
        outcome=reference_route(route,paths)
    else:
        outcome=trial.run("adaptive" if route=="adaptive" else "fixed_cold",paths)
    for i,row in zip(lock["groups"][p],outcome["rows"],strict=True):
        need(row["weights_sha256"]==lock["weights"][i],"Input changed during timed trial")
        row["candidate"]=i
    return outcome


def cpu_key(hw):
    return (hw["cpu"]["model"], hw["cpu"]["logical_cpus"], hw["python"], hw["os"], hw["device_used"])


def audit_receipt(out,lock,rnd,p,route):
    filepath=out/"receipts"/f"r{rnd}_{p}_{route}.json"
    data=load(filepath)
    need((data["round"],data["problem"],data["route"])==(rnd,p,route),"Wrong receipt")
    need(data["protocol_sha256"]==digest(out/"lock.json"),"Receipt protocol differs")
    ids=lock["groups"][p]
    need([r["candidate"] for r in data["rows"]]==ids,"Wrong weight order")
    prefix=0.
    for key,r in zip(ids,data["rows"]):
        need(r["weights_sha256"]==lock["weights"][key] and 0<=r["seconds"]<=r["prefix_seconds"],key)
        need(prefix<=r["prefix_seconds"]<=data["total_seconds"] and r["nodes"]>=0,key)
        prefix=r["prefix_seconds"]
        if route=="gauss":
            need(r["decision"]==("accept" if r["approx_distance"]<=float(TOL) else "reject"),key)
        else:
            l,h=Q(r["lower_sq"]),Q(r["upper_sq"])
            need(decision(l,h,TOL)==r["decision"],key)
            if route=="shared":
                bl,bh=Q(r["base_lower_sq"]),Q(r["base_upper_sq"])
                need(bl<=l<=h<=bh and decision(bl,bh,TOL)==r["base_decision"],key)
    return data


def csv_bytes(records):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return f.getvalue().encode("utf8")


def freeze_output(path,data,create):
    if path.exists():
        need(path.read_bytes()==data,f"Archived output differs at {path}")
    elif create:
        partial=path.with_suffix(".partial"); partial.write_bytes(data); partial.replace(path)
    else:
        raise FileNotFoundError(path)


def audit(out,lock,create):
    aggregate,misclass,prefixes,rows_by_run=[],[],[],{}
    sources={}
    for rnd,p,route in lock["schedule"]:
        d=audit_receipt(out,lock,rnd,p,route)
        sources[f"r{rnd}_{p}_{route}.json"]=digest(out/"receipts"/f"r{rnd}_{p}_{route}.json")
        rows=d["rows"]
        rows_by_run[rnd,p,route]=rows
        counts=Counter(r["decision"] for r in rows)
        extra=[b for b in d["builds"] if b.get("role")=="enriched"]
        need(len(extra)<=1,"Expected at most one enriched witness per group")
        base_clock=d["total_seconds"]-fsum(r.get("enrichment_seconds",0.) for r in rows)
        for n in sorted({len(rows),*(i for i in (1,2,4,8,16,32) if i<=len(rows))}):
            record=rows[n-1]
            cumulative=record["prefix_seconds"]
            base_cumulative=cumulative-fsum(i.get("enrichment_seconds",0.) for i in rows[:n])
            prefixes.append(dict(round=rnd,problem=p,route=route,n=n,prefix_seconds=cumulative,
                                 base_prefix_seconds=base_cumulative,cumulative_nodes=sum(i["nodes"] for i in rows[:n])))
        aggregate.append(dict(round=rnd,problem=p,route=route,candidates=len(rows),
            certified=counts["certified"],rejected=counts["above_tolerance"],undecided=counts["undecided"],
            float_accept=counts["accept"],float_reject=counts["reject"],seconds=d["total_seconds"],
            base_seconds=base_clock,builds=len(d["builds"]),build_seconds=fsum(b["seconds"] for b in d["builds"]),
            enriched_builds=len(extra),enrichment_uses=sum("enriched_lower_sq" in r for r in rows),
            base_undecided=sum(r.get("base_decision")=="undecided" for r in rows),
            nodes=sum(r["nodes"] for r in rows),panels=sum(r.get("panels",0) for r in rows)))
    for rnd in range(1,lock["rounds"]+1):
        for p,ids in lock["groups"].items():
            for j,i in enumerate(ids):
                row={r:rows_by_run[rnd,p,r][j] for r in ROUTES}
                sh,cold=row["shared"],row["cold_control"]
                need((sh["base_lower_sq"],sh["base_upper_sq"],sh["base_decision"],sh["nodes"])==
                     (cold["lower_sq"],cold["upper_sq"],cold["decision"],cold["nodes"]),f"Base control {i}")
                lo=max(Q(row[r]["lower_sq"]) for r in ROUTES if r!="gauss")
                hi=min(Q(row[r]["upper_sq"]) for r in ROUTES if r!="gauss")
                need(lo<=hi,f"Disjoint strict assessments {i}")
                absolute="pass" if hi<=TOL**2 else "fail" if lo>TOL**2 else "undecided"
                gaussian=row["gauss"]["decision"]
                if absolute=="undecided":
                    check="unresolved"
                elif (absolute=="pass")== (gaussian=="accept"):
                    check="agreement"
                else:
                    check="false_accept" if gaussian=="accept" else "false_reject"
                misclass.append(dict(round=rnd,problem=p,candidate=i,lower_sq=str(lo),upper_sq=str(hi),
                                     absolute=absolute,floating=gaussian,comparison=check))
    medians=[]
    for p in lock["groups"]:
        for r in ROUTES:
            sample=[s for s in aggregate if s["problem"]==p and s["route"]==r]
            medians.append(dict(problem=p,route=r,rounds=len(sample),
                median_seconds=statistics.median(s["seconds"] for s in sample),
                median_base_seconds=statistics.median(s["base_seconds"] for s in sample),
                median_build_seconds=statistics.median(s["build_seconds"] for s in sample),
                min_seconds=min(s["seconds"] for s in sample),max_seconds=max(s["seconds"] for s in sample)))
    for file,table in (("route_rounds",aggregate),("medians",medians),("prefix_costs",prefixes),("heuristic_check",misclass)):
        freeze_output(out/(file+".csv"),csv_bytes(table),create)
    freeze_output(out/"receipt_hashes.json",(json.dumps(sources,sort_keys=True,indent=2)+"\n").encode(),create)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","verify","worker"))
    parser.add_argument("--pool",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke-limit",type=int,default=0)
    parser.add_argument("--base-only",action="store_true")
    parser.add_argument("--unit",nargs=3,metavar=("ROUND","PROBLEM","ROUTE"))
    args=parser.parse_args()
    out=args.out
    if args.action=="worker":
        need(args.unit is not None,"Missing worker unit")
        rnd,p,r=args.unit; rnd=int(rnd)
        lock=load(out/"lock.json")
        need([rnd,p,r] in lock["schedule"],"Unregistered worker")
        result=worker(r,args.pool,p,lock)
        result.update(route=r,problem=p,round=rnd,protocol_sha256=digest(out/"lock.json"))
        trial.store(out/"receipts"/f"r{rnd}_{p}_{r}.json",result)
        return
    need(args.smoke_limit>=0,"Smoke size cannot be negative")
    rows,groups=select(args.pool,args.smoke_limit)
    lock=make_lock(args.pool,groups,rows,args)
    path=out/"lock.json"
    if path.is_file():
        need(load(path)==lock,"Protocol, inputs or route code changed; choose fresh output")
    else:
        need(args.action=="run","Missing protocol")
        trial.store(path,lock)
    if args.action=="run":
        current=environment("A serial cold study",precision="70 fractional bits; exact rational interval endpoints")
        machine=out/"hardware.json"
        if machine.exists():
            need(cpu_key(load(machine))==cpu_key(current),"Execution environment changed")
        else:
            trial.store(machine,current)
        for rnd,p,r in lock["schedule"]:
            receipt=out/"receipts"/f"r{rnd}_{p}_{r}.json"
            if not receipt.exists():
                cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"worker","--out",str(out),
                     "--pool",str(args.pool),"--unit",str(rnd),p,r]
                subprocess.run(cmd,check=True)
            d=audit_receipt(out,lock,rnd,p,r)
            print(rnd,p,r,round(d["total_seconds"],4),flush=True)
    audit(out,lock,args.action=="run")
    print("Verified every round, cold/shared control equivalence, strict intersections and heuristic decisions.")


if __name__=="__main__":
    main()
