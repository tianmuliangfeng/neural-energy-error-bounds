"""Serial equal-wall-budget sensitivity on two parents and their wide/steep variants."""
import argparse
from datetime import datetime
from fractions import Fraction as F
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from audit import archived_functionals, csvfile
from bench import LOCK, machine, verify
from design import HERE, METHODS, PARENTS, TARGETS, cases, digest, now, save, schedule


PROTOCOL = HERE / "extra_budget_protocol.json"
PROTOCOL_SHA256 = "75a3d9068cec21b8720dfa46462e95bda76b14387a7af1b2fe7a39fd89b0d3ec"


def load(path):
    return json.loads(path.read_bytes())


def spec():
    verify()
    p = load(PROTOCOL)
    assert digest(PROTOCOL) == PROTOCOL_SHA256
    assert p["implementation_lock_sha256"] == digest(LOCK)
    assert p["primary_protocol_sha256"] == digest(HERE / "protocol.json")
    assert list(p["cases"]) == [key for parent in PARENTS for key in (parent, parent + "__wide_steep")]
    assert p["targets"] == TARGETS and p["seconds_per_sweep"] == 15 and p["leaf_guard"] == 131072
    for key, checksum in p["cases"].items():
        assert digest(cases()[key]) == checksum
    return p


def validate(rows, method, cap, targets=TARGETS):
    assert [r["target"] for r in rows] == targets
    previous = (0, 0, 0, 0.)
    for row in rows:
        lo, hi = F(row["lower"]), F(row["upper"])
        assert lo <= hi and F(row["width"]) == hi - lo
        assert row["status"] in ("leaf_budget", "time_budget", "reached")
        assert (hi-lo <= F(row["target"])) == (row["status"] == "reached")
        cells, boxes, points = counts(row)
        assert 2 <= cells <= cap and min(boxes, points) >= 0
        if method == "hermite":
            assert boxes == 2*cells-2 and points == 36*row["quadrature_panels"]
        else:
            assert (cells-2) % 3 == 0 and boxes == 2+4*((cells-2)//3) and points == 0
        current = (cells, boxes, points, row["elapsed_seconds"])
        assert all(a <= b for a, b in zip(previous, current))
        previous = current


def counts(row):
    return (row["cells"], row["box_evals"], row["point_evals"])


def run(out, primary, *, protocol=None, protocol_hash=PROTOCOL_SHA256, supplemental=None):
    p = spec() if protocol is None else protocol
    host = machine()
    for r, key, method in schedule():
        if not (primary / f"r{r}_{key}_{method}.json").is_file():
            raise ValueError("Finish primary timing before supplemental timing")
    for key, method in p["schedule"]:
        path = out / "observations" / f"{key}_{method}.json"
        if path.exists():
            raw = load(path)
            assert raw["protocol_sha256"] == protocol_hash and raw["host"] == host
            validate(raw["rows"], method, p["leaf_guard"], p["targets"])
            continue
        cmd = [sys.executable, "-B", str(HERE / "bench.py"), "worker", method, key,
               "--targets", *p["targets"], "--cap", str(p["leaf_guard"]), "--seconds", str(p["seconds_per_sweep"])]
        started = now()
        t0 = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"),
                                timeout=p["seconds_per_sweep"]+90)
        cold = time.perf_counter()-t0
        if result.returncode:
            raise RuntimeError(f"{key} {method}: {result.stderr}")
        data = json.loads(result.stdout)
        validate(data["rows"], method, p["leaf_guard"], p["targets"])
        save(path, dict(case=key, method=method, protocol_sha256=protocol_hash,
                        weight_sha256=p["cases"][key], implementation_lock_sha256=digest(LOCK), host=host,
                        started_utc=started, ended_utc=now(), cold_sweep_seconds=cold, **data))
        print(f"{key} {method}: {cold:.3f}s", flush=True)
    audit(out, primary, protocol=p, protocol_hash=protocol_hash, supplemental=supplemental)


def intersect(bounds, row):
    lo, hi = F(row["lower"]), F(row["upper"])
    lo, hi = (lo, hi) if bounds is None else (max(bounds[0], lo), min(bounds[1], hi))
    if lo > hi:
        raise ValueError("Disjoint certified enclosures")
    return (lo, hi)


def audit(out, primary, *, protocol=None, protocol_hash=PROTOCOL_SHA256, supplemental=None):
    p = spec() if protocol is None else protocol
    baseline = {key: [] for key in p["cases"]}
    found = {}
    archive = archived_functionals()
    common = {key: archive.get(key) for key in p["cases"]}
    baseline_hashes = {}
    for r, key, method in schedule():
        if key in baseline:
            original = primary / f"r{r}_{key}_{method}.json"
            item = load(original)
            baseline_hashes["primary/" + original.name] = digest(original)
            assert item["lock_sha256"] == digest(LOCK) and item["weight_sha256"] == p["cases"][key]
            validate(item["rows"], method, load(HERE / "protocol.json")["leaf_cap"])
            baseline[key].append(item)
            for row in item["rows"]:
                common[key] = intersect(common[key], row)
    prior = {key: [] for key in p["cases"]}
    if supplemental is not None:
        for key in prior:
            for method in METHODS:
                original = supplemental / "observations" / f"{key}_{method}.json"
                raw = load(original)
                assert raw["protocol_sha256"] == PROTOCOL_SHA256 and raw["weight_sha256"] == p["cases"][key]
                assert raw["case"] == key and raw["method"] == method
                validate(raw["rows"], method, load(PROTOCOL)["leaf_guard"])
                prior[key].append(raw)
                baseline_hashes["supplemental/" + original.name] = digest(original)
                for row in raw["rows"]:
                    common[key] = intersect(common[key], row)
    last_end = None
    checks, pairs = [], []
    for key, method in p["schedule"]:
        raw = load(out / "observations" / f"{key}_{method}.json")
        assert raw["case"] == key and raw["method"] == method
        assert raw["protocol_sha256"] == protocol_hash and raw["weight_sha256"] == p["cases"][key]
        assert raw["implementation_lock_sha256"] == digest(LOCK)
        start, end = (datetime.fromisoformat(raw[k]) for k in ("started_utc", "ended_utc"))
        assert datetime.fromisoformat(p["registered_utc"]) <= start <= end and (last_end is None or last_end <= start)
        last_end = end
        validate(raw["rows"], method, p["leaf_guard"], p["targets"])
        for i, row in enumerate(raw["rows"]):
            same = 0
            for item in baseline[key]:
                ref = item["rows"][i]
                if item["method"] == method and counts(ref) == counts(row):
                    assert (F(ref["lower"]), F(ref["upper"])) == (F(row["lower"]), F(row["upper"]))
                    same += 1
            for item in prior[key]:
                ref = item["rows"][i]
                if item["method"] == method and counts(ref) == counts(row):
                    assert (F(ref["lower"]), F(ref["upper"])) == (F(row["lower"]), F(row["upper"]))
            common[key] = intersect(common[key], row)
            found[key, method, row["target"]] = row
            first = next(item["rows"][i] for item in baseline[key] if item["round"] == 1 and item["method"] == method)
            checks.append(dict(case=key, method=method, target=row["target"], status=row["status"],
                               primary_status=first["status"], primary_width=first["width"],
                               width=row["width"], lower=row["lower"], upper=row["upper"],
                               cells=row["cells"], box_evals=row["box_evals"], point_evals=row["point_evals"],
                               elapsed_seconds=row["elapsed_seconds"], cold_sweep_seconds=raw["cold_sweep_seconds"],
                               original_same_count_equal_endpoints=same))
    for key in p["cases"]:
        for target in p["targets"]:
            g, h = (found[key, method, target] for method in METHODS)
            paired = dict(case=key, target=target)
            for method, row in zip(METHODS, (g, h)):
                for field in ("status", "width", "box_evals", "point_evals", "elapsed_seconds"):
                    paired[f"{method}_{field}"] = row[field]
            paired["matched_time_ratio_G_over_H"] = (
                g["elapsed_seconds"]/h["elapsed_seconds"]
                if g["status"] == h["status"] == "reached" else "")
            pairs.append(paired)
    csvfile(out / "checkpoints.csv", checks)
    csvfile(out / "paired.csv", pairs)
    save(out / "audit.json", dict(protocol_sha256=protocol_hash, sweeps=len(p["schedule"]), rows=len(checks),
         primary_checkpoints_per_case={key: sum(len(i["rows"]) for i in items) for key, items in baseline.items()},
         prior_supplemental_checkpoints_per_case={k: sum(len(i["rows"]) for i in v) for k,v in prior.items()},
         baseline_sha256=baseline_hashes,
         common_exact_intersection_supplemental_primary_and_trained_archive={k:list(map(str,b)) for k,b in common.items()},
         output_sha256={f.name:digest(f) for f in sorted((out / "observations").glob("*.json"))}))
    print(f"Verified {len(checks)} supplemental endpoints and {len(pairs)} paired targets.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run", "audit"])
    parser.add_argument("--out", type=Path, default=HERE / "extra_budget")
    parser.add_argument("--primary", type=Path, default=HERE / "observations")
    args = parser.parse_args()
    if args.action == "verify":
        spec()
        print(PROTOCOL_SHA256)
    elif args.action == "run":
        run(args.out, args.primary)
    else:
        audit(args.out, args.primary)
