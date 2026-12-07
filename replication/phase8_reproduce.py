"""Verify the frozen phase-eight weights, all paired effects, FEM fields and regional errors."""
import argparse
import ast
import csv
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from phase7_benchmark import json_bytes, write_rows
from phase7_train import weight_bytes
from phase8_experiment import (HERE, ROOT, comparisons, results, run_case, totals)
from phase8_cert import certify_file
from phase8_cert_check import check as manufactured_check
from phase8_train import train_case


LOCK, ARCHIVE = ROOT/"lock.json", ROOT/"evidence"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_files(entries, exclude=()):
    pending = [HERE/name for name in entries]
    files = set()
    while pending:
        path = pending.pop()
        if path in files:
            continue
        files.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([n.name for n in node.names] if isinstance(node,ast.Import)
                     else [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in names:
                local = HERE/(name.split(".")[0]+".py")
                if name not in exclude and local.is_file() and local not in files:
                    pending.append(local)
    return files


def locked_inputs():
    files = source_files(("phase8_reproduce.py","phase8_experiment.py","phase8_cert_check.py",
                          "phase8_train_check.py"))
    files.update((ROOT/"protocol.json", ROOT/"development"/"manufactured.json",
                  ROOT/"development"/"training.json",
                  HERE/"phase7"/"evidence"/"case_summary.csv"))
    files.update((HERE/"phase7"/"evidence"/"weights").glob("*.json"))
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(files)}


def freeze(protocol):
    if LOCK.exists() or ARCHIVE.exists():
        raise FileExistsError("Lock or main data already exists")
    sources = locked_inputs()
    manufacturing = manufactured_check()
    regressions = []
    previous = HERE/"phase7"/"evidence"
    with TemporaryDirectory() as tmp:
        for case in read_csv(previous/"case_summary.csv"):
            name,a,k = (case[x] for x in ("case","interface","kappa"))
            net,_,_ = train_case(a,k,"physical","legacy")
            path = Path(tmp)/(name+".json")
            path.write_bytes(weight_bytes(net))
            if path.read_bytes()!=(previous/"weights"/path.name).read_bytes():
                raise ValueError(f"Historical training mismatch {name}")
            cert = certify_file(path,**protocol["network"])
            if (str(cert["lower_sq"]),str(cert["upper_sq"]))!=(case["net_lower_sq"],case["net_upper_sq"]):
                raise ValueError(f"Historical certificate mismatch {name}")
            regressions.append(dict(case=name,weights=digest(path),D=cert["D"],U=cert["U"]))
            print(f"Development regression {name} reproduced its weights and exact endpoints.",flush=True)
    if locked_inputs()!=sources:
        raise RuntimeError("Causal source changed during freeze checks")
    with LOCK.open("xb") as file:
        file.write(json_bytes(dict(locked_utc=utc(),causal_inputs=sources,manufactured=manufacturing,
                                   historical_regression=regressions)))
    print(f"Locked {len(sources)} causal sources and inputs before main training.",flush=True)


def hashes(base):
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(base.rglob("*"))
            if p.is_file() and p!=base/"receipt.json"}


def check_tables(out, protocol, destination):
    blocks = [json.loads((out/"checkpoints"/(case+".json")).read_bytes()) for case,_,_ in protocol["cases"]]
    rows = [r for b in blocks for r in b["requests"]]
    fem = [r for b in blocks for r in b["finite_element"]]
    if len(rows)!=8*len(blocks) or len({(r["case"],r["training"],r["coordinate"],r["route"]) for r in rows})!=len(rows):
        raise ValueError("Missing or repeated neural requests")
    absolute_sq = F(protocol["absolute_tolerance"])**2
    expected = {(r["case"],r["coordinate"],r["training"]) for r in rows
                if r["route"]=="frozen" and r["decision"]=="certified"}
    matched = [(r["case"],r["coordinate"],r["training"]) for r in fem if r["kind"]=="matched"]
    direct = [r for r in fem if r["kind"]=="direct"]
    if (set(matched)!=expected or len(matched)!=len(expected) or len(direct)!=len(blocks)
        or {r["case"] for r in direct} != {c[0] for c in protocol["cases"]}
        or any(F(r["fem_target_sq"])!=absolute_sq for r in direct)):
        raise ValueError("Incorrect direct or matched finite-element comparison")
    for r in rows:
        if digest(out/r["weight_file"])!=r["weights_sha256"]:
            raise ValueError("Request references a different predictor")
        needs_fem = r["decision"]!="certified"
        if needs_fem!=bool(r["fallback_seconds"]) or (r["route"]=="fresh")!=bool(r["training_seconds"]):
            raise ValueError("Inconsistent request times")
        if needs_fem and not (out/r["fem_file"]).is_file():
            raise ValueError("Fallback field missing")
        if needs_fem and (F(r["fem_target_sq"])!=absolute_sq or r["delivered"]!=(r["fem_decision"]=="certified")):
            raise ValueError("Inconsistent certified fallback delivery")
    for r in fem+[r for r in rows if "fem_file" in r]:
        if digest(out/r["fem_file"])!=r["fem_sha256"]:
            raise ValueError("Request references a different finite-element field")
    for name,tab in (("requests",rows),("fem",fem),
                     ("paired_differences",comparisons(rows,protocol["cases"])),
                     ("batch_costs",totals(rows,fem,protocol))):
        write_rows(destination/(name+".csv"),tab)
        if (destination/(name+".csv")).read_bytes()!=(out/(name+".csv")).read_bytes():
            raise ValueError(f"{name} cannot be reconstructed from the measured requests")
    return rows,fem


def record(protocol):
    from phase8_audit import audit
    work = ROOT/"in_progress"
    if ARCHIVE.exists():
        raise FileExistsError("Original archive already exists; run without --record")
    for sub in ("weights","training","checkpoints"):
        (work/sub).mkdir(parents=True,exist_ok=True)
    if not (work/"start.json").exists():
        (work/"start.json").write_bytes(json_bytes(dict(lock_sha256=digest(LOCK),started_utc=utc())))
    stamp = json.loads((work/"start.json").read_bytes())
    if stamp["lock_sha256"]!=digest(LOCK):
        raise ValueError("Working directory belongs to another protocol")
    for i,case in enumerate(protocol["cases"]):
        checkpoint = work/"checkpoints"/(case[0]+".json")
        if not checkpoint.exists():
            block = run_case(i,case,protocol,work)
            tmp = checkpoint.with_suffix(".partial")
            tmp.write_bytes(json_bytes(block))
            tmp.replace(checkpoint)
    rows,fem = results(work,protocol)
    print("All online decisions, fallbacks and matched targets finished. Starting independent audit.",flush=True)
    audit(protocol,work,rows,fem,work,recertify=False)
    with TemporaryDirectory() as tmp:
        check_tables(work,protocol,Path(tmp))
    audit_sources = {p.relative_to(HERE).as_posix():digest(p)
                     for p in source_files(("phase8_audit.py","phase8_local.py"))}
    receipt = dict(**stamp,completed_utc=utc(),files=hashes(work),audit_sources=audit_sources,
                   python=platform.python_version(),platform=platform.platform())
    (work/"receipt.json").write_bytes(json_bytes(receipt))
    work.rename(ARCHIVE)


def verify(protocol,retrain):
    from phase8_audit import audit
    receipt = json.loads((ARCHIVE/"receipt.json").read_bytes())
    if (receipt["lock_sha256"]!=digest(LOCK) or receipt["files"]!=hashes(ARCHIVE) or
        any(digest(HERE/name)!=h for name,h in receipt["audit_sources"].items())):
        raise RuntimeError("Archive or audit source differs from the recorded hash list")
    manufactured_check()
    with TemporaryDirectory() as temp:
        out = Path(temp)
        rows,fem = check_tables(ARCHIVE,protocol,out)
        if retrain:
            for r in rows:
                if r["route"]!="fresh":
                    continue
                net,trace,_ = train_case(r["interface"],r["kappa"],r["coordinate"],r["training"])
                path = ARCHIVE/r["weight_file"]
                if path.read_bytes()!=weight_bytes(net) or (ARCHIVE/"training"/path.name).read_bytes()!=json_bytes(trace):
                    raise ValueError(f"Retraining mismatch: {path.name}")
        audit(protocol,ARCHIVE,rows,fem,out,recertify=True)
        for name in ("global_audit","regional_audit","diagnostics"):
            def stable(path):
                return [{k:v for k,v in row.items() if not k.endswith("seconds")}
                        for row in read_csv(path/(name+".csv"))]
            rebuilt,archived = stable(out),stable(ARCHIVE)
            # Only the supplementary direct floating-point comparison permits
            # library-dependent roundoff. All rigorous endpoints must match exactly.
            approx = {"coarse_direct_sq","fine_direct_sq","refinement_delta_sq"}
            if len(rebuilt)!=len(archived) or any(set(new)!=set(old) or
                any(not isclose(float(v),float(old[k]),abs_tol=1e-13,rel_tol=1e-9)
                    if k in approx else v!=old[k] for k,v in new.items())
                for new,old in zip(rebuilt,archived)):
                raise ValueError(f"Independent {name} differs")
    print("Verified 24 frozen predictors, paired bounds, measured costs, regional errors and FEM deliveries.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--lock",action="store_true",help="run manufactured and historical checks, freeze once")
    mode.add_argument("--record",action="store_true",help="first locked measurement run")
    mode.add_argument("--retrain",action="store_true",help="also rebuild all 24 frozen weights and their traces")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions enabled")
    protocol = json.loads((ROOT/"protocol.json").read_bytes())
    if args.lock:
        freeze(protocol)
        return
    if json.loads(LOCK.read_bytes())["causal_inputs"]!=locked_inputs():
        raise RuntimeError("Causal input changed after the pre-test lock")
    if args.record:
        record(protocol)
    else:
        verify(protocol,args.retrain)


if __name__=="__main__":
    main()
