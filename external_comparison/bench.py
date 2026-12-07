"""Source lock, serial comparison runner and isolated worker."""
import argparse
import ast
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from design import HERE, PROJECT, CAP, SECONDS, TARGETS, cases, digest, now, save, schedule, verify_protocol

LOCK = HERE / "implementation_lock.json"
NATIVE = HERE / "build" / ("external_adapter.exe" if os.name == "nt" else "external_adapter")
REFERENCE = PROJECT / "completion/evidence/case_costs.csv"


def software():
    files = {HERE / name for name in ("design.py", "bench.py", "ours.py", "external_adapter.py",
                                      "external_adapter.cpp", "msys2-ucrt64.lock.json")}
    from external_adapter import UPSTREAM
    files.add(UPSTREAM)
    pending = [HERE / "ours.py"]
    scanned = set()
    while pending:
        src = pending.pop()
        if src in scanned:
            continue
        scanned.add(src)
        files.add(src)
        for node in ast.walk(ast.parse(src.read_text(encoding="utf-8-sig"))):
            names = [node.module] if isinstance(node, ast.ImportFrom) else (
                [n.name for n in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                candidate = PROJECT / ((name or "") + ".py")
                if candidate.is_file() and candidate not in scanned:
                    pending.append(candidate)
    return {p.relative_to(PROJECT).as_posix():
            hashlib.sha256(p.read_text(encoding="utf-8-sig").encode()).hexdigest()
            for p in sorted(files)}


def cpu():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def machine():
    return dict(system=platform.platform(), machine=platform.machine(), cpu=cpu(),
                logical_processors=os.cpu_count(), python=platform.python_version(),
                executable=sys.executable, native_sha256=digest(NATIVE))


def freeze():
    verify_protocol()
    if LOCK.exists():
        raise SystemExit("An implementation lock already exists")
    save(LOCK, dict(locked_utc=now(), protocol_sha256=digest(HERE/"protocol.json"),
                    source_sha256_lf=software(), archive_reference_sha256=digest(REFERENCE),
                    original_machine=machine()))


def verify():
    verify_protocol()
    manifest = json.loads(LOCK.read_bytes())
    assert manifest["source_sha256_lf"] == software(), "Integration source provenance mismatch"
    assert manifest["protocol_sha256"] == digest(HERE/"protocol.json")
    assert manifest["archive_reference_sha256"] == digest(REFERENCE)
    return manifest


def worker(method, case, targets, cap, seconds):
    start = time.perf_counter()
    if method == "grundler":
        from external_adapter import integrate
    else:
        from ours import integrate
    after_import = time.perf_counter()
    records = integrate(cases()[case], list(map(Fraction,targets)), cap, seconds)
    print(json.dumps(dict(rows=records, import_seconds=after_import-start,
                          worker_seconds=time.perf_counter()-start)))


def validate(rows):
    assert [r["target"] for r in rows] == TARGETS
    for row in rows:
        lo, hi = Fraction(row["lower"]), Fraction(row["upper"])
        assert lo <= hi and row["status"] in ("reached", "time_budget", "leaf_budget")
        assert (hi-lo <= Fraction(row["target"])) == (row["status"]=="reached"), row
        assert 2 <= row["cells"] <= CAP and min(row["box_evals"],row["point_evals"]) >= 0
        assert row["elapsed_seconds"] >= 0


def run(out, primary=False):
    lock = verify()
    host = machine()
    if out.resolve() == (HERE/"observations").resolve():
        assert host["native_sha256"] == lock["original_machine"]["native_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    manifest_hash = digest(LOCK)
    for r,key,method in schedule():
        if primary and r > 1:
            break
        path = out/f"r{r}_{key}_{method}.json"
        if path.exists():
            existing = json.loads(path.read_bytes())
            assert existing["lock_sha256"] == manifest_hash
            validate(existing["rows"])
            continue
        command = [sys.executable,"-B",str(Path(__file__).resolve()),"worker",method,key]
        wall_start = now()
        start = time.perf_counter()
        result = subprocess.run(command, capture_output=True, encoding="utf-8",
                                env=dict(os.environ, PYTHONUTF8="1"), timeout=SECONDS+90)
        cold_seconds = time.perf_counter()-start
        if result.returncode:
            raise RuntimeError(f"{r} {key} {method}\n{result.stderr}")
        data = json.loads(result.stdout)
        validate(data["rows"])
        save(path, dict(round=r,case=key,method=method,lock_sha256=manifest_hash,
                        weight_sha256=digest(cases()[key]),started_utc=wall_start,
                        ended_utc=now(),cold_sweep_seconds=cold_seconds,host=host,**data))
        print(f"{r} {key} {method} {cold_seconds:.3f}s",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    p=sub.add_parser("run")
    p.add_argument("--out",type=Path,default=HERE/"rerun")
    p.add_argument("--primary",action="store_true")
    w=sub.add_parser("worker")
    w.add_argument("method",choices=["grundler","hermite"])
    w.add_argument("case",choices=cases())
    w.add_argument("--targets",nargs="+",default=TARGETS)
    w.add_argument("--cap",type=int,default=CAP)
    w.add_argument("--seconds",type=float,default=SECONDS)
    args=parser.parse_args()
    if args.action=="freeze":
        freeze()
    elif args.action=="verify":
        verify()
        print("Verified protocol, all 30 weights and integration sources.")
    elif args.action=="worker":
        worker(args.method,args.case,args.targets,args.cap,args.seconds)
    else:
        run(args.out,args.primary)
