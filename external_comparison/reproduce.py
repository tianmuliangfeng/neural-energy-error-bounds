"""Build the pinned public baseline and reproduce the registered comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from design import HERE, METHODS, TARGETS, cases, digest


def execute(*args, capture=False):
    cmd=[sys.executable,"-B",*map(str,args)]
    if capture:
        return json.loads(subprocess.check_output(cmd,cwd=HERE,encoding="utf-8"))
    subprocess.run(cmd,cwd=HERE,check=True)


def replay(case):
    """Check exact archived endpoints on deterministic grids, ignoring wall speed."""
    for method in METHODS:
        raw=json.loads((HERE/"observations"/f"r1_{case}_{method}.json").read_bytes())
        rows=raw["rows"]
        cap=max(row.get("certificate_cells",row["cells"]) for row in rows)
        replayed=execute("bench.py","worker",method,case,"--targets",*TARGETS,
                         "--cap",cap,"--seconds",3600,capture=True)["rows"]
        for old,new in zip(rows,replayed):
            assert (old["lower"],old["upper"])==(new["lower"],new["upper"]), (case,method,old["target"])
        print(f"Verified all four exact endpoint pairs for {case}, {method}.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived",action="store_true",help="quickly audit archived raw evidence")
    parser.add_argument("--case",choices=list(cases()),help="replay one archived case at fixed leaf counts")
    parser.add_argument("--all-fixed",action="store_true",help="replay all primary rational endpoints")
    parser.add_argument("--out",type=Path,default=HERE/"rerun",help="new timings, distinct from archive")
    args=parser.parse_args()
    out=args.out.resolve()
    if out==(HERE/"observations").resolve():
        parser.error("Choose a destination separate from the registered observations")
    if args.archived:
        from external_adapter import UPSTREAM
        from build_external import verified_head
        if not UPSTREAM.is_file():
            from build_external import fetch_upstream
            fetch_upstream()
        verified_head()
        execute("audit.py","--out",out/"archived_audit")
        frozen=json.loads((HERE/"results/audit.json").read_bytes())
        audited=json.loads((out/"archived_audit/audit.json").read_bytes())
        if frozen!=audited:
            raise ValueError("Archived receipt hashes or exact intersections changed")
        print(f"Verified {audited['sweeps']} archived sweeps and {audited['checkpoint_rows']} width records.")
        from extra_budget import spec
        spec()
        extra=HERE/"extra_budget"
        checks=json.loads((extra/"audit.json").read_bytes())["output_sha256"]
        if len(checks)!=8 or any(digest(extra/"observations"/p)!=h for p,h in checks.items()):
            raise ValueError("Supplemental receipt hashes changed")
        print("Verified eight additional registered sensitivity receipts.")
        from tight_pairs import spec as tight_spec
        tight_spec()
        tight=HERE/"tight_pairs"
        checks=json.loads((tight/"audit.json").read_bytes())["output_sha256"]
        if len(checks)!=4 or any(digest(tight/"observations"/p)!=h for p,h in checks.items()):
            raise ValueError("Tight-target receipt hashes changed")
        print("Verified four illustrative tighter-target receipts.")
        execute("revision_budget.py", "verify")
    else:
        execute("build_external.py","--bootstrap-windows","--fetch-upstream","--validate",
                "--validation-output",out/"validation"/"upstream_replay.json")
        execute("bench.py","verify")
        for check in ("check_external.py","check_ours.py"):
            execute(check,capture=True)
        if args.case or args.all_fixed:
            for name in (cases() if args.all_fixed else [args.case]):
                replay(name)
        else:
            execute("bench.py","run","--out",out/"observations")
            execute("audit.py","--in",out/"observations","--out",out/"results")
            execute("extra_budget.py","run","--primary",out/"observations","--out",out/"extra_budget")
            execute("tight_pairs.py","run","--primary",out/"observations","--supplemental",
                    out/"extra_budget","--out",out/"tight_pairs")
            execute("revision_budget.py", "run", "--primary", out/"observations",
                    "--out", out/"revision_budget")
            execute("stress_diagnostic.py","--observations",out/"observations",
                    "--output",out/"stress_diagnostic.json")
