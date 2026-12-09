"""Single post hoc serial timing pass of adaptive certificates with and without caching."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter


def load(path):
    return json.loads(path.read_bytes())


def timed_group(args, problem, arm):
    v2 = args.study.resolve()
    os.environ["V2_ANC"] = str(args.anc.resolve())
    sys.path[:0] = [str(v2 / "experiments" / "assessment"), str(v2)]
    import trial
    from completion_cert import certify_file

    full = v2 / "full_run"
    lock = load(full / "assessment" / "lock.json")
    ids = lock["groups"][problem]
    manifest = load(full / "AB" / "candidates.json")["candidates"]
    paths = [full / "AB" / manifest[i]["path"] for i in ids]
    if arm == "cached":
        reference = load(args.results / f"{problem}_cached_adaptive.json")
    else:
        reference = load(full / "assessment" / "receipts" / f"r1_{problem}_adaptive.json")
    trial.reset()
    shared = {} if arm == "cached" else None
    measured = []
    begin = perf_counter()
    for path in paths:
        # None starts fresh certificate state and rebuilds the Hermite rule on
        # each call. A shared dictionary keeps both witness and rule caches.
        result = certify_file(path, cache=shared)
        measured.append((result["weights_sha256"], str(result["lower_sq"]), str(result["upper_sq"]),
                         result["nodes"], result["decision"]))
    elapsed = perf_counter() - begin
    for i, actual, old in zip(ids, measured, reference["rows"], strict=True):
        expected = tuple(old[k] for k in ("weights_sha256", "lower_sq", "upper_sq", "nodes", "decision"))
        if actual != expected or actual[0] != lock["weights"][i] or i != old["candidate"]:
            raise ArithmeticError(f"Non-reproducible adaptive result: {i}, {arm}")
    return dict(problem=problem, arm=arm, networks=len(measured), seconds=elapsed,
                decisions=dict(Counter(x[-1] for x in measured)), nodes=sum(x[-2] for x in measured))


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "timings.json").exists():
        raise FileExistsError(f"Use a fresh output folder: {args.out}")
    records = []
    for j, problem in enumerate(("P1", "P2", "P3", "P4")):
        arms = ("cold", "cached") if j % 2 == 0 else ("cached", "cold")
        for arm in arms:
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--study", str(args.study), "--anc", str(args.anc),
                       "--results", str(args.results), "--out", str(args.out),
                       "--unit", problem, arm]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            row = json.loads(result.stdout)
            records.append(row)
            print(problem, arm, row["seconds"], flush=True)
    totals = {arm: sum(r["seconds"] for r in records if r["arm"] == arm) for arm in ("cold", "cached")}
    receipt = dict(design="single serial pass, fresh process per PDE and arm, shared candidate order",
                   python=platform.python_version(), platform=platform.platform(),
                   cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                   logical_cpus=os.cpu_count(), records=records, seconds=totals)
    (args.out / "timings.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--anc", required=True, type=Path)
    cli.add_argument("--results", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--unit", nargs=2, metavar=("PROBLEM", "ARM"))
    args = cli.parse_args()
    if args.unit:
        print(json.dumps(timed_group(args, *args.unit)))
    else:
        run(args)
