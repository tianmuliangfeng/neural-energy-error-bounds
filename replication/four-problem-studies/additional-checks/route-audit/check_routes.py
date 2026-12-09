"""Audit all six routes against the frozen pool, historic endpoints and Fourier check."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
TOL_SQ = Q(3, 200) ** 2
ARCHIVED = ("adaptive", "shared", "distance", "cold_control")
ADDED = ("cached_adaptive", "matched_distance")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def classify(lo, hi):
    check(0 <= lo <= hi, "invalid energy-error interval")
    if hi <= TOL_SQ and hi <= 4 * lo:
        return "certified"
    return "above_tolerance" if lo > TOL_SQ else "undecided"


def directed_root(value, upper):
    scaled = value * (1 << 140)
    low = isqrt(scaled.numerator // scaled.denominator)
    return Q(low + int(upper and low * low < scaled), 1 << 70)


def audit_distance(row, fields):
    used = [key for key in ("base", "enriched") if key in row]
    check(("enriched" in used) == (row["base"]["decision"] == "undecided"), "distance refinement trigger")
    bounds = []
    for key in used:
        stage = row[key]
        eta = directed_root(Q(fields[key]["upper_sq"]), True)
        check(eta == Q(stage["reference_eta"]), "reference radius")
        d_lo, d_hi = map(Q, (stage["distance_lower_sq"], stage["distance_upper_sq"]))
        lo = max(Q(0), directed_root(d_lo, False) - eta) ** 2
        hi = (directed_root(d_hi, True) + eta) ** 2
        check((Q(stage["lower_sq"]), Q(stage["upper_sq"]), stage["decision"]) ==
              (lo, hi, classify(lo, hi)), "distance triangle enclosure")
        bounds.append((lo, hi))
    check((Q(row["lower_sq"]), Q(row["upper_sq"])) ==
          (max(t[0] for t in bounds), min(t[1] for t in bounds)), "distance intersection")
    check(row["nodes"] == sum(row[k]["nodes"] for k in used), "distance node count")


def audit(abc, folder, timing):
    total = defaultdict(Counter)
    by_problem = defaultdict(Counter)
    base_distance = Counter()
    with ZipFile(abc) as archive:
        def read(name):
            return archive.read("arxiv_v2/full_run/" + name)
        def load(name):
            return json.loads(read(name))
        lock_bytes = read("assessment/lock.json")
        protocol_hash = sha256(lock_bytes).hexdigest()
        lock = json.loads(lock_bytes)
        band_rows = csv.DictReader(StringIO(read("posthoc/physical_band_check.csv").decode()))
        bands = {row["candidate"]: row for row in band_rows}
        original_hashes = load("assessment/receipt_hashes.json")
        for prob, ids in lock["groups"].items():
            check(len(ids) == len(set(ids)) == 48, prob)
            receipts = {}
            for route in ARCHIVED:
                for rnd in range(1, 4):
                    name = f"r{rnd}_{prob}_{route}.json"
                    raw = read("assessment/receipts/" + name)
                    check(sha256(raw).hexdigest() == original_hashes[name], name)
                    doc = json.loads(raw)
                    receipts[route, rnd] = doc
            for route in ADDED:
                doc = json.loads((folder / f"{prob}_{route}.json").read_bytes())
                check((doc["route"], doc["problem"]) == (route, prob), str((route, prob)))
                receipts[route, 1] = doc
            for doc in receipts.values():
                check(doc["protocol_sha256"] == protocol_hash, "protocol")
                check([r["candidate"] for r in doc["rows"]] == ids, "registered candidate order")
            fields = {r["role"]: r for r in receipts["shared", 1]["builds"]}
            for i, key in enumerate(ids):
                band = bands[key]
                lo, hi = Q(band["posthoc_lower_sq"]), Q(band["posthoc_upper_sq"])
                cold = receipts["adaptive", 1]["rows"][i]["decision"]
                cached = receipts["cached_adaptive", 1]["rows"][i]["decision"]
                check(cold == cached, f"cold/cached decisions differ: {key}")
                for (route, rnd), doc in receipts.items():
                    r = doc["rows"][i]
                    check(r["weights_sha256"] == lock["weights"][key], key)
                    lower, upper = Q(r["lower_sq"]), Q(r["upper_sq"])
                    cls = classify(lower, upper)
                    check(cls == r["decision"], key)
                    lo, hi = max(lo, lower), min(hi, upper)
                    if rnd > 1:
                        old = receipts[route, 1]["rows"][i]
                        for field in ("lower_sq", "upper_sq", "nodes"):
                            check(r[field] == old[field], f"round disagreement {key} {field}")
                        continue
                    total[route][cls] += 1
                    total[route]["nodes"] += r["nodes"]
                    by_problem[route, prob][cls] += 1
                    by_problem[route, prob]["nodes"] += r["nodes"]
                    if route == "matched_distance":
                        audit_distance(r, fields)
                        base_distance[r["base"]["decision"]] += 1
                check(lo <= hi, f"disjoint certified enclosures: {key}")
    print("Original three rounds, two further routes and Fourier-functional intersections: 192 verified.")
    print("route,certified,above_tolerance,undecided,nodes")
    for route in ARCHIVED + ADDED:
        x = total[route]
        print(route, x["certified"], x["above_tolerance"], x["undecided"], x["nodes"], sep=",")
    print("Matched-distance base decisions:", dict(base_distance))
    print("New routes by problem (certified, above_tolerance, undecided):")
    for route in ADDED:
        for prob in lock["groups"]:
            x = by_problem[route, prob]
            print(route, prob, x["certified"], x["above_tolerance"], x["undecided"], sep=",")
    run = json.loads(timing.read_bytes())
    schedule = [(p, arm) for j, p in enumerate(("P1", "P2", "P3", "P4"))
                for arm in (("cold", "cached") if j % 2 == 0 else ("cached", "cold"))]
    check([(r["problem"], r["arm"]) for r in run["records"]] == schedule, "timing schedule")
    sums = Counter()
    for r in run["records"]:
        route = "adaptive" if r["arm"] == "cold" else "cached_adaptive"
        expected = by_problem[route, r["problem"]]
        counts = {k: n for k, n in expected.items() if k != "nodes"}
        check(r["networks"] == sum(counts.values()) and r["decisions"] == counts, "timing decisions")
        check(r["nodes"] == expected["nodes"] and r["seconds"] > 0, "timing receipt")
        sums[r["arm"]] += r["seconds"]
    check(dict(sums) == run["seconds"], "timing sums")
    print("Single serial timing pass (seconds):", dict(sums))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--abc", type=Path, default=HERE.parent / "abc-replication.zip")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--timing", type=Path, default=HERE / "timing" / "timings.json")
    options = parser.parse_args()
    audit(options.abc, options.results, options.timing)
