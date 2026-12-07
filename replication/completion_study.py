"""Run or independently verify the fully preregistered certificate delivery study."""
import argparse
import ast
import csv
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import get_clock_info

from completion_audit import audit,reference_check
from completion_benchmark import (HERE,ROOT,atomic_write,batch,cases,cold,inputs,jobs,
                                  measure_training,request,weight_path)
from completion_diagnostics import run_diagnostics
from completion_summary import read_trials,summarize
from phase7_benchmark import json_bytes


LOCK=ROOT/"lock.json"
EVIDENCE=ROOT/"evidence"
WORK=ROOT/"in_progress"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def all_hashes(path):
    return {p.relative_to(path).as_posix():digest(p) for p in sorted(path.rglob("*"))
            if p.is_file() and p!=path/"receipt.json"}


def sources():
    # Include development pressure tests and the source-transitive independent audit.
    pending=list(HERE.glob("completion*.py"))
    visited=set()
    while pending:
        p=pending.pop()
        if p in visited:
            continue
        visited.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            modules=([n.name for n in node.names] if isinstance(node,ast.Import) else
                     [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in modules:
                local=HERE/(name.split(".")[0]+".py")
                if local.is_file() and local not in visited:
                    pending.append(local)
    visited.update((ROOT/"protocol.json",HERE/"completion_plan.md"))
    for directory in ("stress","development"):
        visited.update(p for p in (ROOT/directory).rglob("*") if p.is_file())
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(visited)}


def prior_data(protocol):
    """Check concrete archival PDE records, including nested weight specifications."""
    matches=set()
    wanted={(F(a),F(k)) for _,a,k,_ in cases(protocol)}
    inventory={}
    known=set()
    def visit(row,p):
        if isinstance(row,list):
            for x in row:
                if isinstance(x,(dict,list)):
                    visit(x,p)
            return
        if not isinstance(row,dict):
            return
        x=row.get("interface",row.get("alpha"))
        k=row.get("kappa")
        if isinstance(x,(str,int,float)) and isinstance(k,(str,int,float)):
            try:
                pair=F(str(x)),F(str(k))
            except (ValueError,ZeroDivisionError):
                pass
            else:
                known.add(tuple(map(str,pair)))
                if pair in wanted:
                    matches.add(p.relative_to(HERE).as_posix())
        for v in row.values():
            if isinstance(v,(dict,list)):
                visit(v,p)
    for ext in ("*.csv","*.json"):
        for p in sorted(HERE.rglob(ext)):
            if ROOT in p.parents:
                continue
            inventory[p.relative_to(HERE).as_posix()]=digest(p)
            if p.suffix==".json":
                visit(json.loads(p.read_bytes()),p)
            else:
                with p.open(encoding="utf-8-sig",newline="") as f:
                    for row in csv.DictReader(f):
                        visit(row,p)
    return dict(files=inventory,explicit_prior_geometries=sorted(known),
                overlapping_geometry_records=sorted(matches))


def freeze(protocol):
    if any(p.exists() for p in (LOCK,WORK,EVIDENCE)):
        raise FileExistsError("First holdout measurements require a pristine lock")
    before=sources()
    history=prior_data(protocol)
    if history["overlapping_geometry_records"]:
        raise ValueError(history["overlapping_geometry_records"])
    from completion_fem_check import check as fem_check
    from completion_reference_check import check as analytic_check
    fcheck=fem_check()
    ref=reference_check()
    analytic=analytic_check()
    dev=ROOT/"development"/"certificate_checks.json"
    if not dev.is_file() or not (ROOT/"stress"/"results.json").is_file():
        raise ValueError("Historical or manufactured development outputs missing")
    # Exercise real delivery paths on historical material inputs only.
    demo=[]
    with TemporaryDirectory() as tmp:
        out=Path(tmp)
        fixture=dict(protocol,interfaces=["2/5"],conductivities=["2"],coordinates=["resistance"])
        inputs(out,fixture)
        for case,c in jobs(fixture):
            state={}
            rows=[request(case,c,m,out,fixture,state if m=="new" else None)
                  for m in ("new","legacy","direct")]
            again=request(case,c,"new",out,fixture,state)
            if not all(r["delivered"] for r in rows) or not again["reused_field"]:
                raise RuntimeError("Development delivery or reuse failed")
            for r in rows[:2]:
                if r["net"]["decision"]=="certified":
                    matched=request(case,c,"matched_"+r["route"],out,fixture,target=r["net"]["upper_sq"])
                    assert matched["delivered"]
            demo.append(dict(case=case[0],decisions=[r["net"]["decision"] for r in rows[:2]],
                             U=[r["net"]["U"] for r in rows[:2]],returned_field=rows[0]["returned_id"]))
    if before!=sources():
        raise RuntimeError("Sources changed while locking")
    # 'x' makes accidental resealing impossible.
    with LOCK.open("xb") as stream:
        stream.write(json_bytes(dict(locked_utc=now(),sources=before,history=history,development=demo,
                                    manufactured_fem=fcheck,independent_reference=ref,analytic_checks=analytic)))
    print(f"Sealed {len(before)} source/fixture hashes. No previous record of the 12 holdout PDEs.",flush=True)


def check_lock():
    lock=json.loads(LOCK.read_bytes())
    if lock["sources"]!=sources():
        raise RuntimeError("Preregistered sources or development inputs changed")
    for p,h in lock["history"]["files"].items():
        if digest(HERE/p)!=h:
            raise RuntimeError("Historical evidence changed: "+p)
    return lock


def record(protocol):
    if EVIDENCE.exists():
        raise FileExistsError("Archived study exists; use verification or --remeasure")
    WORK.mkdir(exist_ok=True)
    stamp=WORK/"start.json"
    if not stamp.exists():
        atomic_write(stamp,json_bytes(dict(started_utc=now(),lock_sha256=digest(LOCK))))
    start=json.loads(stamp.read_bytes())
    if start["lock_sha256"]!=digest(LOCK):
        raise ValueError("Interrupted run used another protocol")
    run(WORK,protocol)
    receipt=dict(**start,completed_utc=now(),python=platform.python_version(),
                 platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),
                 timer_resolution_seconds=get_clock_info("perf_counter").resolution,files=all_hashes(WORK))
    atomic_write(WORK/"receipt.json",json_bytes(receipt))
    WORK.rename(EVIDENCE)


def run(out,protocol):
    inputs(out,protocol)
    for rr in range(1,protocol["rounds"]+1):
        cold(rr,protocol,out)
        batch(rr,protocol,out)
    summarize(out,out,protocol)
    print("All timed requests completed. Starting independent PDE and field audits.",flush=True)
    audit(out,protocol,out,recertify=False)
    run_diagnostics(out,out)


def exact_request(r):
    def remove_clocks(data):
        if isinstance(data,dict):
            return {k:remove_clocks(v) for k,v in data.items() if k!="seconds" and not k.endswith("_seconds")}
        if isinstance(data,(list,tuple)):
            return [remove_clocks(v) for v in data]
        return data
    return json_bytes(remove_clocks(r))


def replay_online(protocol,scratch):
    # Return actual fields into fresh storage, without mutating the original archive.
    for source in ("weights","problems"):
        (scratch/source).mkdir(exist_ok=True)
        for path in (EVIDENCE/source).glob("*.json"):
            (scratch/source/path.name).write_bytes(path.read_bytes())
    unique={}
    for block in read_trials(EVIDENCE/"cold"):
        for r in block["requests"]:
            key=(r["case"],r["coordinate"],r["route"])
            if exact_request(unique.setdefault(key,r))!=exact_request(r):
                raise ValueError("Cold reruns differed beyond elapsed time")
    for case,c in jobs(protocol):
        name=case[0]
        for key,original in unique.items():
            if key[:2]!=(name,c):
                continue
            m=key[2]
            target=original["target_sq"] if m.startswith("matched_") else None
            redo=request(case,c,m,scratch,protocol,target=target)
            if exact_request(redo)!=exact_request(original):
                raise ValueError(f"Different cold endpoint, history, fallback or field: {key}")
        print(f"Replayed cold requests and matched solves for {name} {c}.",flush=True)
    streams={}
    for block in read_trials(EVIDENCE/"batch"):
        rows=block["requests"]
        m=rows[0]["route"]
        if any(exact_request(a)!=exact_request(b) for a,b in zip(streams.setdefault(m,rows),rows,strict=True)):
            raise ValueError("Reusable runs differed beyond elapsed time")
    for m,rows in streams.items():
        state={}
        for (case,c),original in zip(jobs(protocol),rows,strict=True):
            redo=request(case,c,m,scratch,protocol,state)
            if exact_request(redo)!=exact_request(original):
                raise ValueError(f"Different reusable {m} field or bounds at {case[0]}/{c}")
        print(f"Replayed all {len(rows)} requests in the {m} stream.",flush=True)


def verify(protocol,*,retrain=False):
    from completion_cert_check import development, OUT as historical_receipt
    from completion_enriched import check as check_enriched
    from completion_fem_check import check as check_fem
    from completion_reference_check import check as check_reference
    from completion_stress import check_results
    receipt=json.loads((EVIDENCE/"receipt.json").read_bytes())
    locked=json.loads(LOCK.read_bytes())
    if not locked["locked_utc"]<receipt["started_utc"]<receipt["completed_utc"]:
        raise ValueError("Invalid preregistration chronology")
    if receipt["lock_sha256"]!=digest(LOCK) or all_hashes(EVIDENCE)!=receipt["files"]:
        raise ValueError("Archived evidence hashes differ")
    if development()!=json.loads(historical_receipt.read_bytes()):
        raise ValueError("Historical certificate regression differs")
    check_results()
    check_enriched()
    check_fem()
    check_reference()
    with TemporaryDirectory() as temp:
        scratch=Path(temp)
        summarize(EVIDENCE,scratch,protocol)
        if retrain:
            inputs(scratch,protocol)
            for d in ("weights","training","problems"):
                if all_hashes(scratch/d)!=all_hashes(EVIDENCE/d):
                    raise ValueError("Fresh fit differs: "+d)
        replay_online(protocol,scratch)
        audit(EVIDENCE,protocol,scratch,recertify=False)
        run_diagnostics(EVIDENCE,scratch,reuse_times=EVIDENCE/"diagnostic_times.json")
        for p in scratch.iterdir():
            if p.is_file() and p.read_bytes()!=(EVIDENCE/p.name).read_bytes():
                raise ValueError("Regenerated artifact differs: "+p.name)
    print("Verified exact endpoints, classifications, witnesses, matched FEM, cost tables and independent reference.",flush=True)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--lock",action="store_true")
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--retrain",action="store_true",help="also rebuild all holdout weights and optimization traces")
    mode.add_argument("--remeasure",action="store_true",help="repeat the three paired timing rounds in temporary storage")
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    protocol=json.loads((ROOT/"protocol.json").read_bytes())
    if args.lock:
        freeze(protocol)
        return
    check_lock()
    if args.record:
        record(protocol)
    elif args.remeasure:
        with TemporaryDirectory() as work:
            dest=Path(work)
            run(dest,protocol)
            if all_hashes(dest/"weights")!=all_hashes(EVIDENCE/"weights"):
                raise ValueError("Measured run used different weights")
            print((dest/"cold_totals.csv").read_text(encoding="utf-8"))
    else:
        verify(protocol,retrain=args.retrain)


if __name__=="__main__":
    main()
