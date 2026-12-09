"""Audit all six routes against the frozen pool, historic endpoints and Fourier check."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isclose, isqrt
from pathlib import Path
import statistics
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


def audit_unified(unified, orig_lock, protocol_hash, by_problem, gauss_by_problem):
    lock_path = unified / "lock.json"
    ulock = json.loads(lock_path.read_bytes())
    ulock_hash = sha256(lock_path.read_bytes()).hexdigest()
    routes = ["adaptive", "shared", "distance", "gauss", "cold_control", "matched_distance", "cached_adaptive"]
    check(ulock["original_assessment_lock_sha256"] == protocol_hash, "unified original lock mismatch")
    check(ulock["groups"] == orig_lock["groups"] and ulock["weights"] == orig_lock["weights"], "unified pool mismatch")
    check(ulock["routes"] == routes and ulock["rounds"] == 3, "unified routes/rounds mismatch")
    runner = HERE / "run_unified_timing.py"
    key = "full_run/six_route_timing_pcore/run_unified_timing.py"
    check(ulock["source_hashes"][key] == sha256(runner.read_bytes()).hexdigest(), "unified runner hash mismatch")
    expected_sched = [
        [rnd, p, r]
        for rnd in range(1, 4)
        for j, p in enumerate(orig_lock["groups"])
        for r in routes[(rnd - 1 + j) % len(routes):] + routes[:(rnd - 1 + j) % len(routes)]
    ]
    check(ulock["schedule"] == expected_sched, "unified rotation schedule mismatch")
    p_cpus = set(ulock["scheduling_policy"]["p_cpus"])
    check(p_cpus and ulock["scheduling_policy"]["affinity_mask"] == hex(sum(1 << c for c in p_cpus)), "unified P-core mask")
    hashes = json.loads((unified / "receipt_hashes.json").read_bytes())
    expected_names = {f"r{rnd}_{p}_{r}.json" for rnd, p, r in expected_sched}
    check(set(hashes) == expected_names and all(len(v) == 64 for v in hashes.values()), "unified receipt hashes")
    with (unified / "route_rounds.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    check([(int(r["round"]), r["problem"], r["route"]) for r in rows] == [tuple(x) for x in expected_sched], "unified row order")
    for r in rows:
        prob, route = r["problem"], r["route"]
        check(int(r["cpu_start"]) in p_cpus and int(r["cpu_end"]) in p_cpus, f"non-P-core unit {r}")
        check(int(r["candidates"]) == 48 and float(r["seconds"]) > 0, f"invalid unit {r}")
        if route == "gauss":
            g = gauss_by_problem[prob]
            check((int(r["float_accept"]), int(r["float_reject"]), int(r["nodes"])) ==
                  (g["accept"], g["reject"], g["nodes"]), f"unified gauss counts {prob}")
        else:
            exp = by_problem[route, prob]
            check((int(r["certified"]), int(r["rejected"]), int(r["undecided"]), int(r["nodes"])) ==
                  (exp["certified"], exp["above_tolerance"], exp["undecided"], exp["nodes"]), f"unified counts {prob} {route}")
    summary = json.loads((unified / "summary.json").read_bytes())
    check(summary["protocol_sha256"] == ulock_hash and summary["all_archived_receipts_matched"] is True, "unified summary header")
    sa = summary["scheduling_audit"]
    check(sa["units_verified"] == 84 and sa["all_pinned_to_p_cores"] is True and sa["all_on_ac_power"] is True and sa["any_battery_saver"] is False, "unified scheduling audit")
    with (unified / "round_totals.csv").open(encoding="utf-8", newline="") as fh:
        rt_rows = {(int(r["round"]), r["route"]): r for r in csv.DictReader(fh)}
    check(len(rt_rows) == 21, "unified round_totals count")
    for route in routes:
        r_secs, r_pcts = [], []
        for rnd in (1, 2, 3):
            sub = [r for r in rows if int(r["round"]) == rnd and r["route"] == route]
            sec = fsum(float(r["seconds"]) for r in sub)
            bld = fsum(float(r["build_seconds"]) for r in sub)
            pct = 100.0 * bld / sec
            rec = rt_rows[rnd, route]
            check(isclose(sec, float(rec["seconds"]), rel_tol=1e-12, abs_tol=1e-12), f"round total {rnd} {route}")
            check(isclose(pct, float(rec["build_pct"]), rel_tol=1e-12, abs_tol=1e-12), f"build pct {rnd} {route}")
            r_secs.append(sec)
            r_pcts.append(pct)
        st = summary["route_totals"][route]
        check(isclose(statistics.median(r_secs), st["median_seconds"], rel_tol=1e-12, abs_tol=1e-12), f"median {route}")
        check(isclose(statistics.median(r_pcts), st["median_build_pct"], rel_tol=1e-12, abs_tol=1e-12), f"build pct med {route}")
    with (unified / "medians.csv").open(encoding="utf-8", newline="") as fh:
        med_rows = {(r["problem"], r["route"]): r for r in csv.DictReader(fh)}
    check(len(med_rows) == 28, "unified medians count")
    for prob in orig_lock["groups"]:
        for route in routes:
            vals = [float(r["seconds"]) for r in rows if r["problem"] == prob and r["route"] == route]
            check(isclose(statistics.median(vals), float(med_rows[prob, route]["median_seconds"]), rel_tol=1e-12, abs_tol=1e-12),
                  f"problem median {prob} {route}")
    with (unified / "prefix_costs.csv").open(encoding="utf-8", newline="") as fh:
        pref = list(csv.DictReader(fh))
    sizes = [1, 2, 4, 8, 16, 32, 48]
    reuse_out = []
    for prob in orig_lock["groups"]:
        cold = {n: statistics.median(float(x["base_prefix_seconds"]) for x in pref if x["problem"] == prob and x["route"] == "cold_control" and int(x["n"]) == n) for n in sizes}
        shared = {n: statistics.median(float(x["base_prefix_seconds"]) for x in pref if x["problem"] == prob and x["route"] == "shared" and int(x["n"]) == n) for n in sizes}
        fp = next((n for i, n in enumerate(sizes) if all(shared[m] < cold[m] for m in sizes[i:])), None)
        sr = summary["reuse_table"][prob]
        check(isclose(cold[48], sr["cold_median_seconds"], rel_tol=1e-12, abs_tol=1e-12), f"reuse cold {prob}")
        check(isclose(shared[48], sr["shared_base_median_seconds"], rel_tol=1e-12, abs_tol=1e-12), f"reuse shared {prob}")
        check(fp == sr["first_prefix"], f"reuse first_prefix {prob}")
        reuse_out.append((prob, cold[48], shared[48], fp))
    print("Unified 3-round P-core pinned timing (84 units, median 4-problem totals in s):")
    for route in routes:
        st = summary["route_totals"][route]
        print(f"  {route},{st['median_seconds']:.2f},{[round(x, 2) for x in st['round_seconds']]}")
    print(f"Shared witness median build share: {summary['route_totals']['shared']['median_build_pct']:.2f}%")
    print("Unified base reuse (problem,cold_s,shared_base_s,first_prefix):",
          [(p, round(c, 2), round(s, 2), fp) for p, c, s, fp in reuse_out])


def audit(abc, folder, timing, unified):
    total = defaultdict(Counter)
    by_problem = defaultdict(Counter)
    gauss_by_problem = defaultdict(Counter)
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
            gname = f"r1_{prob}_gauss.json"
            graw = read("assessment/receipts/" + gname)
            check(sha256(graw).hexdigest() == original_hashes[gname], gname)
            for grow in json.loads(graw)["rows"]:
                gauss_by_problem[prob][grow["decision"]] += 1
                gauss_by_problem[prob]["nodes"] += grow["nodes"]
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
                    if upper <= TOL_SQ:
                        total[route]["u_le_eps"] += 1
                        if upper > 4 * lower and lower == 0:
                            total[route]["tol_only_zero_lo"] += 1
                    elif lower <= TOL_SQ:
                        total[route]["straddle"] += 1
                    by_problem[route, prob][cls] += 1
                    by_problem[route, prob]["nodes"] += r["nodes"]
                    if route == "matched_distance":
                        audit_distance(r, fields)
                        base_distance[r["base"]["decision"]] += 1
                        blo, bhi = Q(r["base"]["lower_sq"]), Q(r["base"]["upper_sq"])
                        if bhi <= TOL_SQ:
                            base_distance["u_le_eps"] += 1
                        elif blo <= TOL_SQ:
                            base_distance["straddle"] += 1
                    elif route == "shared":
                        blo, bhi = Q(r["base_lower_sq"]), Q(r["base_upper_sq"])
                        if bhi <= TOL_SQ:
                            total["shared_base"]["u_le_eps"] += 1
                        elif blo <= TOL_SQ:
                            total["shared_base"]["straddle"] += 1
                check(lo <= hi, f"disjoint certified enclosures: {key}")
    print("Original three rounds, two further routes and Fourier-functional intersections: 192 verified.")
    print("route,u_le_eps,certified_ratio,above_tolerance,straddle,undecided,tol_only_zero_lo,nodes")
    for route in ARCHIVED + ADDED:
        x = total[route]
        check(x["u_le_eps"] + x["above_tolerance"] + x["straddle"] == 192, f"split sum {route}")
        check((x["u_le_eps"] - x["certified"]) + x["straddle"] == x["undecided"], f"undec split {route}")
        print(route, x["u_le_eps"], x["certified"], x["above_tolerance"], x["straddle"], x["undecided"], x["tol_only_zero_lo"], x["nodes"], sep=",")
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
    audit_unified(unified, lock, protocol_hash, by_problem, gauss_by_problem)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--abc", type=Path, default=HERE.parent / "abc-replication.zip")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--timing", type=Path, default=HERE / "timing" / "timings.json")
    parser.add_argument("--unified", type=Path, default=HERE / "unified-timing")
    options = parser.parse_args()
    audit(options.abc, options.results, options.timing, options.unified)
