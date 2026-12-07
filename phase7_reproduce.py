"""Reproduce the locked holdout and its separate retrospective development timing study."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from phase7_benchmark import HERE, ROOT, benchmark, json_bytes
from phase7_postaudit import audit
import phase7_study as holdout
from phase7_summary import write_summary


DEVELOPMENT = ROOT/"development_pairs"
DEV_CASES = (("dev_centered","1/2","2"),("dev_offcenter","2/5","2"))
SUMMARY_FILES = ("case_summary.csv","batch_summary.csv")


def supplement_protocol():
    protocol = json.loads((ROOT/"protocol.json").read_bytes())
    receipt = json.loads(holdout.LOCK.read_bytes())
    if holdout.sources()!=receipt["sources"]:
        raise ValueError("The original pre-holdout protocol or a locked source changed")
    if protocol["rounds"]!=3 or protocol["development"]!=[[a,k] for _,a,k in DEV_CASES]:
        raise ValueError("The supplementary cases must be the two pre-existing development cases")
    return dict(protocol,cases=[list(case) for case in DEV_CASES])


def hashes(directory):
    return {p.relative_to(directory).as_posix():holdout.digest(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p!=directory/"receipt.json"}


def deterministic_csv(path):
    return [{k:v for k,v in row.items() if k!="seconds" and not k.endswith("_seconds")}
            for row in holdout.read_rows(path)]


def verify_summaries(directory):
    with TemporaryDirectory() as work:
        target = Path(work)
        write_summary(holdout.read_rows(directory/"runs.csv"),target)
        for name in SUMMARY_FILES:
            if (directory/name).read_bytes()!=(target/name).read_bytes():
                raise ValueError(f"Summary is not the aggregation of its own measured data: {name}")


def check_receipt():
    receipt = json.loads((DEVELOPMENT/"receipt.json").read_bytes())
    if (receipt["main_lock_sha256"]!=holdout.digest(holdout.LOCK) or
            receipt["supplement_script_sha256"]!=holdout.digest(Path(__file__)) or
            receipt["files"]!=hashes(DEVELOPMENT)):
        raise ValueError("Development supplement receipt does not match the archived files and scripts")


def compare(original,rerun):
    # Hash comparison for weights, training trajectories, FEM nodal fields,
    # refinement histories, the two-problem protocol and postdecision references.
    measured = {"runs.csv","uncertainty.csv",*SUMMARY_FILES}
    fixed_hashes = lambda path: {k:v for k,v in hashes(path).items() if k not in measured}
    if fixed_hashes(original)!=fixed_hashes(rerun):
        raise ValueError("Retrospective development replay changed a deterministic file")
    for name in ("runs.csv","uncertainty.csv"):
        if deterministic_csv(original/name)!=deterministic_csv(rerun/name):
            raise ValueError(f"Retrospective development replay differs in {name}")
    verify_summaries(original)


def development_pairs(record):
    protocol = supplement_protocol()
    if record and DEVELOPMENT.exists():
        raise FileExistsError("Retrospective development evidence already exists")
    if not record:
        check_receipt()
    with TemporaryDirectory(dir=ROOT if record else None) as temp:
        out = Path(temp)/"development_pairs"
        out.mkdir()
        metadata = dict(
            classification="Retrospective timings on two previously solved development problems",
            denominator="Two phase-six successes, separate from the six locked main cases",
            protocol=protocol,main_lock_sha256=holdout.digest(holdout.LOCK),
        )
        (out/"supplement_protocol.json").write_bytes(json_bytes(metadata))
        started = datetime.now(timezone.utc).isoformat()
        rows = benchmark(protocol,out)
        for name,_,_ in DEV_CASES:
            stem = name.removeprefix("dev_")
            if (out/"weights"/f"{name}.json").read_bytes()!=(HERE/f"phase6_weights_{stem}.json").read_bytes():
                raise ValueError(f"Different phase-six frozen predictor: {name}")
            for n in (1,2,3):
                by_route = {r["route"]:r for r in rows if r["case"]==name and r["round"]==n}
                if set(by_route)!={"frozen","fresh","fem","matched"} or not all(r["delivered"] for r in by_route.values()):
                    raise ValueError(f"Missing successful paired measurement for {name}, round {n}")
                frozen,fresh,matched = (by_route[k] for k in ("frozen","fresh","matched"))
                if (frozen["net_decision"]!="certified" or fresh["net_decision"]!="certified" or
                        fresh["upper_sq"]!=frozen["upper_sq"] or matched["target_sq"]!=frozen["upper_sq"] or
                        matched["fem_upper_sq"]>matched["target_sq"]):
                    raise ValueError(f"Routes do not meet the exact same network target for {name}")
        write_summary(rows,out)
        audit(protocol,out,rows)
        expected = {(c,f) for c,_,_ in DEV_CASES for f in ("network","fem_primary","fem_matched")}
        if {(r["case"],r["field"]) for r in holdout.read_rows(out/"reference_checks.csv")}!=expected:
            raise ValueError("A field is missing its independent Fourier audit")
        verify_summaries(out)
        if record:
            receipt = dict(main_lock_sha256=holdout.digest(holdout.LOCK),
                           supplement_script_sha256=holdout.digest(Path(__file__)),
                           classification=metadata["classification"],started_utc=started,
                           completed_utc=datetime.now(timezone.utc).isoformat(),
                           python=platform.python_version(),platform=platform.platform(),files=hashes(out))
            (out/"receipt.json").write_bytes(json_bytes(receipt))
            out.rename(DEVELOPMENT)
        else:
            compare(DEVELOPMENT,out)
    print("Verified retrospective development pairs, exact matched targets, field audits and measured summaries.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record-development",action="store_true",help="archive only the development supplement, once")
    mode.add_argument("--check-development",action="store_true",help="replay only the development supplement")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if not args.record_development and not args.check_development:
        holdout.main()
    development_pairs(record=args.record_development)


if __name__=="__main__":
    main()
