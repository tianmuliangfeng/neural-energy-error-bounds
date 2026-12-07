"""Reproduce the locked phase-seven comparison and audit all saved fields."""

import argparse
import ast
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from phase7_benchmark import HERE, ROOT, benchmark, execute, initial_weights, json_bytes, write_rows
from phase7_fem_check import check as manufactured_check
from phase7_postaudit import audit
from phase7_reference import development_checks
from phase7_summary import write_summary
from phase7_train import check_development


LOCK = ROOT/"lock.json"
ARCHIVE = ROOT/"evidence"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def sources():
    pending = [Path(__file__).resolve()]
    covered = set()
    while pending:
        p = pending.pop()
        if p in covered:
            continue
        covered.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = [entry.name for entry in node.names] if isinstance(node,ast.Import) else (
                [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in names:
                local = HERE/(name.split(".")[0]+".py")
                if local.is_file() and local not in covered:
                    pending.append(local)
    covered.add(ROOT/"protocol.json")
    return {p.relative_to(HERE).as_posix():digest(p) for p in sorted(covered)}


def development(protocol):
    log = io.StringIO()
    with redirect_stdout(log):
        check_development()
        manufactured = manufactured_check()
        development_checks()
    output = {"independent_development_checks":log.getvalue(),"manufactured":manufactured,"cases":[]}
    with TemporaryDirectory() as work:
        temp = Path(work)
        dev_rows,dev_cases = [],[]
        for stem,(a,k) in zip(("centered","offcenter"),protocol["development"]):
            case = "dev_"+stem
            initial_weights([(case,a,k)],temp)
            assert (temp/"weights"/f"{case}.json").read_bytes()==(HERE/f"phase6_weights_{stem}.json").read_bytes()
            threshold = F(protocol["absolute_tolerance"])**2
            net = execute(case,a,k,"frozen",1,threshold,protocol,temp,temp)
            fresh = execute(case,a,k,"fresh",1,threshold,protocol,temp,temp)
            fem = execute(case,a,k,"fem",1,threshold,protocol,temp,temp)
            matched = execute(case,a,k,"matched",1,net["upper_sq"],protocol,temp,temp)
            dev_rows.extend((net,fresh,fem,matched))
            dev_cases.append((case,a,k))
            assert net["net_decision"]=="certified" and all(x["delivered"] for x in (net,fresh,fem,matched))
            assert fresh["weights_sha256"]==net["weights_sha256"]
            output["cases"].append(dict(name=case,net_U=net["U"],fem_U=fem["fem_U"],
                                        matched_fem_U=matched["fem_U"],weights=net["weights_sha256"]))
            if stem=="centered":
                coarse = dict(protocol,network=dict(protocol["network"],degree=3,max_panels=31))
                failed = execute(case,a,k,"frozen",1,threshold,coarse,temp,temp)
                assert failed["net_decision"]=="undecided" and failed["used_fallback"] and failed["delivered"]
                output["fallback_development"] = {"network":failed["net_decision"],"fem_U":failed["fem_U"]}
        audit(dict(protocol,cases=dev_cases),temp,dev_rows)
        write_rows(temp/"runs.csv",dev_rows)
        write_summary(dev_rows,temp)
        write_summary(read_rows(temp/"runs.csv"),temp/"reaggregate")
        for name in ("case_summary.csv","batch_summary.csv"):
            assert (temp/name).read_bytes()==(temp/"reaggregate"/name).read_bytes()
    return output


def freeze(protocol):
    if LOCK.exists() or ARCHIVE.exists():
        raise FileExistsError("Protocol already locked or main evidence exists")
    before = sources()
    dev = development(protocol)
    if before!=sources():
        raise RuntimeError("Source changed during development checks")
    with LOCK.open("xb") as file:
        file.write(json_bytes(dict(locked_utc=datetime.now(timezone.utc).isoformat(),
                                   sources=before,development=dev)))
    print(f"Development passed. Frozen {len(before)} sources/inputs, lock SHA-256 {digest(LOCK)}.",flush=True)


def read_rows(p):
    with p.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def replay(out):
    # Compare every deterministic endpoint and actual field, ignoring only measured clocks.
    for sub in ("weights","training","fields","history"):
        def hashes(base):
            return {p.name:digest(p) for p in (base/sub).iterdir()}
        if hashes(out)!=hashes(ARCHIVE):
            raise RuntimeError("Replay differs in "+sub)
    for name in ("runs.csv","reference_checks.csv","uncertainty.csv"):
        def exact(base):
            return [{k:v for k,v in row.items() if k!="seconds" and not k.endswith("_seconds")}
                    for row in read_rows(base/name)]
        if exact(out)!=exact(ARCHIVE):
            raise RuntimeError("Replay differs in "+name)
    # Timing summaries are regenerated from each batch's own measured request rows.
    with TemporaryDirectory() as work:
        d = Path(work)
        write_summary(read_rows(ARCHIVE/"runs.csv"),d)
        for name in ("case_summary.csv","batch_summary.csv"):
            if (ARCHIVE/name).read_bytes()!=(d/name).read_bytes():
                raise RuntimeError("Saved timing aggregation differs: "+name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock",action="store_true",help="run development checks and freeze once before holdout")
    mode.add_argument("--record",action="store_true",help="run the first locked batch and save its evidence")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    protocol = json.loads((ROOT/"protocol.json").read_bytes())
    if args.lock:
        freeze(protocol)
        return
    lock = json.loads(LOCK.read_bytes())
    if sources()!=lock["sources"]:
        raise RuntimeError("The protocol or locked source differs from the pre-holdout receipt")
    if args.record==ARCHIVE.exists():
        raise RuntimeError("Use --record only for the first locked batch; otherwise run without flags")
    with TemporaryDirectory(dir=ROOT if args.record else None) as temp:
        out = Path(temp)/"evidence"
        out.mkdir()
        started = datetime.now(timezone.utc).isoformat()
        rows = benchmark(protocol,out)
        write_summary(rows,out)
        audit(protocol,out,rows)
        if args.record:
            (out/"receipt.json").write_bytes(json_bytes(dict(lock_sha256=digest(LOCK),started_utc=started,
                completed_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                platform=platform.platform(),files={p.relative_to(out).as_posix():digest(p)
                    for p in sorted(out.rglob("*")) if p.is_file()})))
            out.rename(ARCHIVE)
        else:
            receipt = json.loads((ARCHIVE/"receipt.json").read_bytes())
            assert receipt["lock_sha256"]==digest(LOCK)
            assert all(digest(ARCHIVE/p)==h for p,h in receipt["files"].items())
            replay(out)
    print("Verified the locked six-case study, fallback deliveries, matched bounds and independent audits.")


if __name__=="__main__":
    main()
