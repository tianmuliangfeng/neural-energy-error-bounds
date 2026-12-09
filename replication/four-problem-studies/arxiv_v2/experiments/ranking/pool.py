"""Compute and replay witness-free rankings of the frozen A/B study pool."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, pairwise
import json
from math import fsum
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path.insert(0, str(V2))
from baseline import activate, ARCHIVES
from hardware import environment

PLAN = json.loads((HERE/"pool_protocol.json").read_bytes())
WIDTHS = PLAN["target_full_widths"]


def need(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
    partial.replace(path)


def inputs(folder):
    index = load(folder/"candidates.json")
    training_lock = folder/"registration/lock.json"
    training = load(training_lock)
    pool = load(folder/"pool.json")
    need(index["lock_sha256"] == digest(training_lock) and index["mode"] == training["mode"], "Training lock")
    rows = index["candidates"]
    ordered = []
    for problem, paths in pool.items():
        ids = sorted((key for key,r in rows.items() if r["problem"]==problem),
                     key=lambda s: sha256(s.encode()).digest())
        need(paths == [rows[key]["path"] for key in ids], "Invalid pool sequence")
        if index["mode"] == "full":
            need(len(ids)==48, "Incomplete full pool")
        for key in ids:
            row = rows[key]
            path = (folder/row["path"]).resolve()
            need(path.is_relative_to(folder.resolve()) and Path(key).name==key and key==row["id"], key)
            weight = load(path)
            problem_data = [weight[a] for a in ("interface","kappa","load")]
            need(problem_data==training["candidate_plan"]["problems"][problem], key)
            need(weight["coordinate"]==row["coordinate"] and digest(path)==row["sha256"], key)
            ordered.append(key)
    need(set(ordered)==set(rows) and len(ordered)==len(rows), "Incomplete manifest")
    if index["mode"]=="full":
        need(len(ordered)==192 and len(pool)==4, "Expected 192 candidates")
    return rows, ordered


def start_worker(flat):
    sys.path[:0] = [flat, str(Path(flat)/"external_comparison")]


def measure(task):
    action, key, path, frozen = task
    if action=="strict":
        from ours import integrate
        rows = integrate(path, WIDTHS, PLAN["leaf_cap"], PLAN["seconds_per_weight"])
        return key, dict(sha256=frozen, checkpoints=rows)
    from stress_diagnostic import PhysicalModel
    data=load(path)
    model=PhysicalModel(dict(data, **data["network"]))
    start=perf_counter()
    coarse,fine=(model.integrate(n) for n in (4,8))
    return key, dict(sha256=frozen, coarse=coarse, fine=fine, seconds=perf_counter()-start)


def unpack(receipt, frozen):
    need(receipt["sha256"]==frozen, "Changed weight")
    rows=receipt["checkpoints"]
    need([r["target"] for r in rows]==WIDTHS, "Missing widths")
    boxes=[]
    for row in rows:
        a,b=Q(row["lower"]),Q(row["upper"])
        need(b-a==Q(row["width"]) and b>=a and row["status"] in ("reached","time_budget","leaf_budget"),
             "Invalid physical functional interval")
        need((b-a<=Q(row["target"]))==(row["status"]=="reached"), "Incorrect target status")
        need(2<=row["certificate_cells"]<=row["cells"]<=PLAN["leaf_cap"], "Incorrect panel counts")
        if boxes:
            a,b=max(a, boxes[-1][0]),min(b, boxes[-1][1])
        need(a<=b,"Disjoint enclosures for same weight"); boxes.append((a,b))
    return boxes


def pair_result(a,b,boxes,numeric,stage):
    al,ah=boxes[a][stage]
    bl,bh=boxes[b][stage]
    low,high=al-bh,ah-bl
    winner=a if high<0 else b if low>0 else None
    fa,fb=numeric[a],numeric[b]
    diff=fa["fine"]-fb["fine"]
    guard=(4*(abs(fa["fine"]-fa["coarse"])+abs(fb["fine"]-fb["coarse"]))
           +64*sys.float_info.epsilon*max(1.,abs(fa["fine"]),abs(fb["fine"])))
    diagnostic="unseparated"
    if winner is not None:
        diagnostic="uncertain" if abs(diff)<=guard else "agrees" if (diff<0)==(winner==a) else "disagrees"
    return dict(a=a,b=b,lower=str(low),upper=str(high),winner=winner,numerical_check=diagnostic)


def summarize(rows, ordered, receipts, numeric):
    boxes={key:unpack(receipts[key],rows[key]["sha256"]) for key in ordered}
    groups=defaultdict(list)
    for key in ordered:
        need(numeric[key]["sha256"]==rows[key]["sha256"],key)
        groups[rows[key]["problem"]].append(key)
    output=[]
    for problem, ids in groups.items():
        tracks=defaultdict(list)
        for key in ids:
            if rows[key]["family"]=="checkpoint":
                tracks[rows[key]["trajectory"]].append(key)
        for stage,target in enumerate(WIDTHS):
            upper=min(boxes[key][stage][1] for key in ids)
            pairs=[pair_result(a,b,boxes,numeric,stage) for a,b in combinations(ids,2)]
            adjacent=[]
            for trajectory,checkpoints in tracks.items():
                chain=sorted(checkpoints,key=lambda c:rows[c]["adam_step"])
                steps=[rows[key]["adam_step"] for key in chain]
                need(len(set(steps))==len(steps),"Repeated checkpoint step")
                for a,b in pairwise(chain):
                    compare=pair_result(a,b,boxes,numeric,stage)
                    verdict="decreased" if compare["winner"]==b else "increased" if compare["winner"]==a else "unseparated"
                    adjacent.append(dict(trajectory=trajectory,from_step=rows[a]["adam_step"],
                                         to_step=rows[b]["adam_step"],verdict=verdict,**compare))
            work=[receipts[k]["checkpoints"][stage] for k in ids]
            output.append(dict(problem=problem, target=target, weights=len(ids),
                target_status=dict(Counter(r["status"] for r in work)), nodes=sum(r["point_evals"] for r in work),
                sum_checkpoint_seconds=fsum(r["elapsed_seconds"] for r in work),
                pairs=len(pairs),strictly_ordered=sum(p["winner"] is not None for p in pairs),
                diagnostic_counts=dict(Counter(p["numerical_check"] for p in pairs)),
                possible_best=[k for k in ids if boxes[k][stage][0]<=upper],
                checkpoint_counts=dict(Counter(r["verdict"] for r in adjacent)),adjacent=adjacent,comparisons=pairs))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","verify","fixed"))
    parser.add_argument("--pool",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    need(args.workers>0,"At least one worker required")
    folder,out=args.pool,args.out
    rows,ordered=inputs(folder)
    flat=activate()
    start_worker(str(flat))
    stamp={"pool_manifests":{p:digest(folder/p) for p in ("registration/lock.json","pool.json","candidates.json")},
           "source":digest(Path(__file__)),"protocol":digest(HERE/"pool_protocol.json"),
           "checksummed_baseline":ARCHIVES}
    lock=out/"lock.json"
    if lock.is_file():
        previous=load(lock)
        need(previous["inputs"]==stamp,"Ranking inputs or code changed")
        if args.action=="run":
            need(previous["workers"]==args.workers,"Run with the original worker setting")
    else:
        need(args.action=="run","No completed run at this destination")
        write(lock,dict(inputs=stamp,workers=args.workers,
                        hardware=environment("physical functional ranking and floating diagnostic", "cpu")))
    files={}
    for stage in ("strict","diagnostic"):
        missing=[key for key in ordered if not (out/stage/(key+".json")).is_file()]
        if missing:
            need(args.action=="run","Missing receipts")
            tasks=[(stage,key,folder/rows[key]["path"],rows[key]["sha256"]) for key in missing]
            started=perf_counter()
            if args.workers==1:
                for key,record in map(measure,tasks):
                    write(out/stage/(key+".json"),record)
            else:
                with ProcessPoolExecutor(args.workers,initializer=start_worker,initargs=(str(flat),)) as pool:
                    for key,record in pool.map(measure,tasks):
                        write(out/stage/(key+".json"),record)
            timing=out/"timings"/(stage+"_"+str(len(ordered)-len(missing))+".json")
            write(timing,dict(stage=stage, workers=args.workers, keys=missing,
                              batch_wall_seconds=perf_counter()-started))
        files[stage]={key:load(out/stage/(key+".json")) for key in ordered}
    report=summarize(rows,ordered,files["strict"],files["diagnostic"])
    manifest={stage:{key:digest(out/stage/(key+".json")) for key in ordered} for stage in files}
    result=dict(inputs=stamp,receipts=manifest,groups=report)
    archived=out/"results.json"
    if archived.is_file():
        need(load(archived)==result,"Ranking archive differs from recomputation")
    else:
        need(args.action=="run","Ranking summary missing")
        write(archived,result)
    if args.action=="fixed":
        from ours import integrate
        for key in ordered:
            checkpoint=files["strict"][key]["checkpoints"]
            cap=max(row["certificate_cells"] for row in checkpoint)
            new=integrate(folder/rows[key]["path"],WIDTHS,cap,10**9)
            need([(r["lower"],r["upper"]) for r in checkpoint]==[(r["lower"],r["upper"]) for r in new],
                 f"Fixed-mesh reconstruction differs for {key}")
    for row in report:
        print(row["problem"],row["target"],row["strictly_ordered"],"/",row["pairs"],"strictly ordered;",
              len(row["possible_best"]),"possible best;",row["checkpoint_counts"])


if __name__=="__main__":
    main()
