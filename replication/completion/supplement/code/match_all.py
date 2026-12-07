"""Supplement the preregistered cold matches with new exact targets in warm streams.

From the project root run python -B completion/supplement/match_all.py --record
once after the main archive is sealed. Use --verify to rerun every distinct cold
match and all three repetitions for each additional target in temporary storage.
The supplement reports the original and the extra timing populations separately.
"""
import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))

from completion_benchmark import jobs, request, weight_path
from completion_fem import audit_field
from completion_study import all_hashes, check_lock, exact_request
from phase5_certify import decision
from phase7_benchmark import json_bytes


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(archive,protocol):
    expected_jobs=[(p[0],c) for p,c in jobs(protocol)]
    rounds=range(1,protocol["rounds"]+1)
    expected_cold={(i,name,c) for i in rounds for name,c in expected_jobs}
    expected_batch={(i,m) for i in rounds for m in ("new","legacy","direct","assess")}
    actual_cold=set()
    actual_batch=set()
    hits={}
    matches={}
    weights={(name,c):digest(weight_path(archive,name,c)) for name,c in expected_jobs}
    for stream in ("cold","batch"):
        for path in sorted((archive/stream).glob("*.json")):
            b=load(path)
            i,rows=b["round"],b["requests"]
            if stream=="cold":
                job=(rows[0]["case"],rows[0]["coordinate"])
                key=(i,*job)
                if key in actual_cold or any((r["case"],r["coordinate"])!=job for r in rows):
                    raise ValueError("Duplicate or mixed cold block")
                actual_cold.add(key)
                primary={r["route"]:r for r in rows}
                required={"new","legacy","direct"}
                for m in ("new","legacy"):
                    net=primary[m]["net"]
                    if net["decision"]=="certified":
                        ref="matched_"+m
                        required.add(ref)
                        if F(primary[ref]["target_sq"])!=F(net["upper_sq"]):
                            raise ValueError("Original matched solve used a different target")
                if set(primary)!=required or len(primary)!=len(rows):
                    raise ValueError("Missing or duplicated cold route")
            else:
                route=rows[0]["route"]
                if ((i,route) in actual_batch or any(r["route"]!=route for r in rows)
                        or [(r["case"],r["coordinate"]) for r in rows]!=expected_jobs):
                    raise ValueError("Missing, duplicated or reordered reusable request")
                actual_batch.add((i,route))
            for pos,r in enumerate(rows,1):
                name,c,route=r["case"],r["coordinate"],r["route"]
                origin=dict(stream=stream,round=i,position=pos,route=route,block=path.relative_to(archive).as_posix())
                if route.startswith("matched_"):
                    key=name,c,F(r["target_sq"])
                    matches.setdefault(key,[]).append((origin,r))
                net=r.get("net")
                if net:
                    lo,hi=F(net["lower_sq"]),F(net["upper_sq"])
                    if (net["weights_sha256"]!=weights[name,c] or
                            net["decision"]!=decision(lo,hi,F(protocol["tolerance"]))):
                        raise ValueError("Mismatched frozen predictor or decision")
                    if net["decision"]=="certified":
                        hits.setdefault((name,c,hi),[]).append(dict(origin,lower_sq=str(lo)))
    if actual_cold!=expected_cold or actual_batch!=expected_batch or not set(matches)<=set(hits):
        raise ValueError("Incomplete primary archive")
    for key,entries in matches.items():
        if {o["round"] for o,r in entries}!=set(rounds):
            raise ValueError("A preregistered cold target failed to reproduce across rounds")
    return hits,matches,weights


def check_field(base,r,problem,target,checked):
    fem=r["fem"]
    rel=r["fem_field"]
    field=base/rel
    history=base/r["fem_history"]
    if r["returned_id"]!=rel or field.stem!=digest(field) or history.stem!=digest(history):
        raise ValueError("Returned FEM field or content address differs")
    key=(base,r["case"],rel)
    if key not in checked:
        checked[key]=audit_field(problem["interface"],problem["kappa"],load(field),problem["load"])
    result=checked[key]
    for k in ("primal_score","dual_energy","oscillation","eta_sq","upper_sq"):
        if result[k]!=F(fem[k]):
            raise ValueError(f"Reintegrated field differs in {k}")
    if list(result["local_gaps"])!=list(map(F,fem["local_gaps"])):
        raise ValueError("Reintegrated material defects differ")
    reached=result["upper_sq"]<=target
    if (F(r["target_sq"])!=target or F(fem["target_sq"])!=target or
        F(r["returned_upper_sq"])!=result["upper_sq"] or
        r["delivered"]!=reached or (fem["decision"]=="certified")!=reached or
        r["reused_field"] or fem["reused"]):
        raise ValueError("Wrong precision, starting state or delivery decision")
    if not all(isfinite(r[k]) and r[k]>=0 for k in ("seconds","fem_seconds")):
        raise ValueError("Invalid measured time")


def cold_request(case,c,key,work,archive,protocol,route):
    rel=Path("problems")/(case[0]+".json")
    (work/"problems").mkdir(exist_ok=True,parents=True)
    copyfile(archive/rel,work/rel)
    # Match the primary benchmark's timer, input loading, empty state and FEM options.
    r=request(case,c,route,work,protocol,state=None,target=key[2])
    return json.loads(json_bytes(r))


def run(archive,protocol,dest,work,*,verify):
    hits,matches,weights=inventory(archive,protocol)
    cases={case[0]:case for case,c in jobs(protocol)}
    rounds=protocol["rounds"]
    details=[]
    summary=[]
    extra=0
    origins_total=0
    checked={}
    for name,c,target in sorted(hits):
        key=(name,c,target)
        origins=hits[key]
        origins_total+=len(origins)
        registered=matches.get(key,[])
        population="preregistered_cold" if registered else "supplementary_cold"
        tag=sha256(json_bytes([name,c,str(target)])).hexdigest()
        problem=load(archive/"problems"/(name+".json"))
        trials=[]
        if registered:
            # Keep each observed route and repetition. A duplicate endpoint can have
            # more than three primary timings when the two engines hit it exactly.
            for origin,r in registered:
                trials.append((origin["round"],r,archive,origin["route"]))
            if verify:
                route=registered[0][1]["route"]
                replay=cold_request(cases[name],c,key,work,archive,protocol,route)
                for _,r,_,_ in trials:
                    if exact_request(dict(replay,route=r["route"]))!=exact_request(r):
                        raise ValueError("Preregistered matched field, history or endpoint changed")
        else:
            extra+=1
            path=dest/"trials"/(tag+".json")
            recorded=load(path) if verify else []
            if verify and len(recorded)!=rounds:
                raise ValueError("A supplementary timing repetition is missing")
            for i in range(1,rounds+1):
                r=cold_request(cases[name],c,key,work,archive,protocol,"matched_supplement")
                if verify:
                    if exact_request(recorded[i-1])!=exact_request(r):
                        raise ValueError("Supplementary matched endpoint, field or history changed")
                    r=recorded[i-1]
                else:
                    recorded.append(r)
                for prop in ("fem_field","fem_history"):
                    rel=Path(r[prop])
                    if verify:
                        if digest(work/rel)!=digest(dest/rel):
                            raise ValueError("Rebuilt supplementary witness or history differs")
                    else:
                        (dest/rel).parent.mkdir(parents=True,exist_ok=True)
                        copyfile(work/rel,dest/rel)
                trials.append((i,r,dest,r["route"]))
            if not verify:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(json_bytes(recorded))
        outcomes=[]
        for i,r,base,route in trials:
            # Reintegrate identical field bytes once, validate every trial row.
            check_field(base,r,problem,target,checked)
            outcomes.append(dict(round=i,route=route,field=r["fem_field"],history=r["fem_history"],
                                 decision=r["fem"]["decision"],delivered=r["delivered"],
                                 returned_upper_sq=r["returned_upper_sq"],returned_U=r["fem"]["U"],
                                 seconds=r["seconds"],fem_seconds=r["fem_seconds"]))
        row=dict(case=name,coordinate=c,weights_sha256=weights[name,c],network_upper_sq=str(target),
                 population=population,certifications=len(origins),cold_matches=len(registered),
                 supplementary_matches=0 if registered else rounds,successful_matches=sum(o["delivered"] for o in outcomes),
                 attempted_matches=len(outcomes),all_matched=all(o["delivered"] for o in outcomes))
        summary.append(row)
        details.append(dict(row,origins=origins,matching_outcomes=outcomes))
    obj=dict(certifications_counting_rounds_and_routes=origins_total,distinct_exact_targets=len(hits),
             targets_with_original_cold_match=len(matches),supplementary_targets=extra,
             supplementary_trials=extra*rounds,unique_reintegrated_fields=len(checked),
             all_targets_delivered=all(r["all_matched"] for r in summary),endpoints=details)
    destination=work if verify else dest
    (destination/"coverage.json").write_bytes(json_bytes(obj))
    columns="case coordinate weights_sha256 network_upper_sq population certifications cold_matches supplementary_matches successful_matches attempted_matches all_matched".split()
    with (destination/"coverage.csv").open("w",newline="",encoding="utf-8") as s:
        w=csv.DictWriter(s,columns,lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    if verify and any((dest/f).read_bytes()!=(work/f).read_bytes() for f in ("coverage.csv","coverage.json")):
        raise ValueError("Reconstructed coverage changed")
    print(f"{len(hits)} distinct certified targets, {len(matches)} with registered cold trials, "
          f"{extra} additional targets, {extra*rounds} additional trials, "
          f"{sum(r['all_matched'] for r in summary)} targets delivered in every matching trial.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    archive=PROJECT/"completion"/"evidence"
    dest=HERE/"all_matches"
    if args.record and dest.exists():
        raise FileExistsError("The supplement exists. Use --verify.")
    check_lock()
    main_receipt=archive/"receipt.json"
    receipt=load(main_receipt)
    if all_hashes(archive)!=receipt["files"]:
        raise ValueError("Original benchmark files differ from the sealed receipt")
    lock=PROJECT/"completion"/"lock.json"
    if receipt["lock_sha256"]!=digest(lock):
        raise ValueError("Original archive was generated under a different lock")
    provenance=dict(source_sha256=digest(Path(__file__)),primary_receipt_sha256=digest(main_receipt),
                    primary_lock_sha256=digest(lock))
    protocol=load(PROJECT/"completion"/"protocol.json")
    with TemporaryDirectory(dir=HERE) as tmp:
        staging=Path(tmp)
        work=staging/"replay"
        work.mkdir()
        if args.record:
            new=staging/"archive"
            new.mkdir()
            run(archive,protocol,new,work,verify=False)
            (new/"receipt.json").write_bytes(json_bytes(dict(provenance,files=all_hashes(new))))
            new.rename(dest)
        else:
            if load(dest/"receipt.json")!=dict(provenance,files=all_hashes(dest)):
                raise ValueError("Supplementary receipt differs from the measured files or source")
            run(archive,protocol,dest,work,verify=True)


if __name__=="__main__":
    main()
