"""Replay witness-free within-PDE rankings and reclassify frozen error certificates."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import runpy
import sys
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = "Two-Sided-Bounds-on-the-Energy-Norm-Error-of-Frozen-Neural-Networks-for-Layered-Diffusion"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(archive, protocol):
    ext = archive / "external_comparison"
    src = ext if (ext / "stress_diagnostic.py").is_file() else ext / "code"
    protocols = ext if (ext / "protocol.json").is_file() else ext / "protocols"
    plan = protocols / "protocol.json"
    lock = protocols / "implementation_lock.json"
    registered = read_json(plan)
    lock_data = read_json(lock)
    need(hash_file(plan) == lock_data["protocol_sha256"], "Wrong integrator protocol")
    need("physical f throughout" in registered["signed_functional"], "Expected physical F_f")
    diagnostic_source = src / "stress_diagnostic.py"
    diag_archive = ext / "validation/stress_diagnostic.json"
    diagnostics = {row["case"]: row for row in read_json(diag_archive)["cases"]}
    physical_model = runpy.run_path(str(diagnostic_source))["PhysicalModel"]
    evidence = archive / "completion/evidence/case_costs.csv"
    need(hash_file(evidence) == lock_data["archive_reference_sha256"], "Wrong certificate archive")
    inputs = {"external_comparison/protocols/protocol.json": hash_file(plan),
              "external_comparison/protocols/implementation_lock.json": hash_file(lock),
              "external_comparison/code/stress_diagnostic.py": hash_file(diagnostic_source),
              diag_archive.relative_to(archive).as_posix(): hash_file(diag_archive),
              evidence.relative_to(archive).as_posix(): hash_file(evidence)}
    records = {}
    numeric = {}
    public = {}
    for batch in ("extra_budget", "revision_budget"):
        checkpoints = ext / batch / "checkpoints.csv"
        inputs[checkpoints.relative_to(archive).as_posix()] = hash_file(checkpoints)
        with checkpoints.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] == "grundler" and Q(row["target"]) == Q(1, 10000):
                    need(row["case"] not in public, "Duplicate public reference case")
                    public[row["case"]] = [row["lower"], row["upper"]]
    for name, entry in sorted(registered["frozen_inputs"].items()):
        path = archive / entry["path"]
        receipt_path = ext / "observations" / f"r1_{name}_hermite.json"
        receipt = read_json(receipt_path)
        need((receipt["case"], receipt["round"], receipt["method"]) == (name, 1, "hermite"), name)
        need(receipt["lock_sha256"] == inputs["external_comparison/protocols/implementation_lock.json"], name)
        need(hash_file(path) == receipt["weight_sha256"] == entry["sha256"], name)
        inputs[receipt_path.relative_to(archive).as_posix()] = hash_file(receipt_path)
        weight = read_json(path)
        pde = [str(Q(weight["interface"])), str(Q(weight["kappa"])), weight["load"]]
        stages = {}
        intersection = None
        need([row["target"] for row in receipt["rows"]] == registered["thresholds_full_width"], name)
        for row in receipt["rows"]:
            left, right = Q(row["lower"]), Q(row["upper"])
            need(right - left == Q(row["width"]) and left <= right, name)
            need((row["status"] == "reached") == (right - left <= Q(row["target"])), name)
            if intersection is None:
                intersection = (left, right)
            else:
                intersection = (max(intersection[0], left), min(intersection[1], right))
            need(intersection[0] <= intersection[1], f"Disjoint enclosures for {name}")
            if row["target"] in protocol["target_full_widths"]:
                stages[row["target"]] = dict(raw=[str(left), str(right)],
                    enclosure=list(map(str, intersection)), status=row["status"],
                    checkpoint_seconds=row["elapsed_seconds"], completed_cells=row["certificate_cells"])
        need(set(stages) == set(protocol["target_full_widths"]), name)
        ref_low, ref_high = map(Q, public[name])
        need(max(ref_low, intersection[0]) <= min(ref_high, intersection[1]), name)
        records[name] = dict(pde=pde, weight_sha256=entry["sha256"], cohort=entry["cohort"],
                             coordinate=weight.get("coordinate", "physical"), targets=stages,
                             posthoc_public_F=public[name])
        if name in diagnostics:
            diag = diagnostics[name]
            need(diag["weights_sha256"] == entry["sha256"] and entry["cohort"] == "stress", name)
            levels = {r["panels_per_axis_per_material"]: r["estimate"] for r in diag["levels"]}
            panels = (32, 64)
            estimates = [levels[n] for n in panels]
        else:
            need(entry["cohort"] == "trained", name)
            model = physical_model(weight)
            panels = (4, 8)
            estimates = [model.integrate(n) for n in panels]
        numeric[name] = dict(panels=list(panels), F=estimates,
                             change=abs(estimates[1] - estimates[0]))
    need(Counter(row["cohort"] for row in records.values()) == {"trained": 24, "stress": 6},
         "Incomplete weight set")
    return records, numeric, inputs


def rank(records, estimates, protocol):
    groups = defaultdict(list)
    for name, row in records.items():
        groups[tuple(row["pde"])].append(name)
    detail = []
    summaries = []
    for population in ("all_twelve", "review_four"):
        selected = {p: nodes for p, nodes in groups.items()
                    if population == "all_twelve" or list(p) in protocol["review_problems"]}
        need(len(selected) == (12 if population == "all_twelve" else 4), population)
        for cohort in protocol["cohorts"]:
            for target in protocol["target_full_widths"]:
                counts = Counter()
                seconds = []
                for pde, pool in sorted(selected.items()):
                    names = [n for n in pool if cohort == "trained_plus_stress" or records[n]["cohort"] == "trained"]
                    boxes = {n: tuple(map(Q, records[n]["targets"][target]["enclosure"])) for n in names}
                    best_upper = min(h for _, h in boxes.values())
                    possible = [n for n in names if boxes[n][0] <= best_upper]
                    counts["predictors"] += len(names)
                    counts["target_reached"] += sum(records[n]["targets"][target]["status"] == "reached" for n in names)
                    counts["singleton_minimizers"] += len(possible) == 1
                    seconds.extend(records[n]["targets"][target]["checkpoint_seconds"] for n in names)
                    pairs = []
                    for a, b in itertools.combinations(names, 2):
                        low, high = boxes[a][0] - boxes[b][1], boxes[a][1] - boxes[b][0]
                        winner = a if high < 0 else b if low > 0 else None
                        counts["pairs"] += 1
                        counts["ordered"] += winner is not None
                        checks = {}
                        for key in ("error_sq", "posthoc_public_F"):
                            if key not in records[a] or key not in records[b]:
                                continue
                            al, ah = map(Q, records[a][key])
                            bl, bh = map(Q, records[b][key])
                            reference_winner = a if ah < bl else b if bh < al else None
                            checks[key] = reference_winner
                            counts[key + "_orders"] += reference_winner is not None
                            if reference_winner and winner:
                                need(winner == reference_winner, f"Contradictory strict signs for {a}, {b}")
                                counts[key + "_confirms_ranked"] += 1
                        agrees = None
                        if winner is not None:
                            loser = b if winner == a else a
                            agrees = estimates[winner]["F"][-1] < estimates[loser]["F"][-1]
                            counts["agrees_with_floating_order"] += agrees
                        pairs.append(dict(a=a, b=b, E_a_squared_minus_E_b_squared=list(map(str, (low, high))),
                                          lower_error=winner, floating_order_agrees=agrees,
                                          posthoc_interval_comparisons=checks))
                    detail.append(dict(population=population, cohort=cohort, target=target, pde=pde,
                                       possible_minimizers=possible, pairs=pairs))
                summaries.append(dict(population=population, cohort=cohort, target=target, pdes=len(selected),
                                      counts=dict(sorted(counts.items())),
                                      sum_archived_checkpoint_seconds=math.fsum(seconds)))
    return detail, summaries


def sensitivity(archive, records, protocol):
    with (archive / "completion/evidence/case_costs.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["engine"] == "new"]
    expected = {name for name, r in records.items() if r["cohort"] == "trained"}
    seen = set()
    for row in rows:
        name = row["case"] + "_" + row["coordinate"]
        need(name in expected - seen, "Mismatch or duplicate in certificate archive")
        seen.add(name)
        low, high = Q(row["lower_sq"]), Q(row["upper_sq"])
        field = records[name]
        need(field["pde"] == [row["interface"], row["kappa"], row["load"]], name)
        need(field["coordinate"] == row["coordinate"] and 0 <= low <= high, name)
        field["error_sq"] = [str(low), str(high)]
        field["archived_decision"] = row["decision"]
    need(seen == expected, "Missing trained certificates")
    result = []
    choices = protocol["threshold_sensitivity"]
    for eps, beta in itertools.product(choices["epsilon"], choices["beta"]):
        decisions = {}
        for name in sorted(seen):
            low, high = map(Q, records[name]["error_sq"])
            if high <= Q(eps)**2 and high <= Q(beta)**2 * low:
                decision = "certified"
            elif low > Q(eps)**2:
                decision = "above_tolerance"
            else:
                decision = "undecided"
            if Q(eps) == Q(3, 200) and Q(beta) == 2:
                need(decision == records[name]["archived_decision"], name)
            decisions[name] = decision
        counts = Counter(decisions.values())
        result.append(dict(epsilon=eps, beta=beta, certified=counts["certified"],
            above_tolerance=counts["above_tolerance"], undecided=counts["undecided"], decisions=decisions))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--write", action="store_true", help="replace this pilot's two result files")
    args = parser.parse_args()
    if args.project_root is None:
        sys.path.insert(0, str(HERE.parents[1]))
        from baseline import activate
        archive = activate()
    else:
        paths = [args.project_root / "code/replication", args.project_root / "replication", args.project_root]
        archive = next((p for p in paths if (p / "completion/evidence").is_dir()), None)
        if archive is None:
            parser.error("pass the authoring project, public code checkout, or extracted ancillary root")
    protocol = read_json(HERE / "protocol.json")
    records, estimates, inputs = fields(archive, protocol)
    thresholds = sensitivity(archive, records, protocol)
    detail, summaries = rank(records, estimates, protocol)
    strict = dict(protocol_sha256=hash_file(HERE / "protocol.json"), source_file_sha256=inputs,
                  fields=records, rank_summary=summaries, groups=detail, sensitivity=thresholds)
    strict_text = json.dumps(strict, indent=2, sort_keys=True, allow_nan=False) + "\n"
    diag_text = json.dumps(estimates, indent=2, sort_keys=True, allow_nan=False) + "\n"
    strict_path = HERE / "results.json"
    diagnostics_path = HERE / "gauss_diagnostics.json"
    if args.write:
        strict_path.write_bytes(strict_text.encode("utf-8"))
        diagnostics_path.write_bytes(diag_text.encode("utf-8"))
    else:
        need(strict_path.read_text(encoding="utf-8") == strict_text, "Exact replay differs")
        previous = read_json(diagnostics_path)
        need(previous.keys() == estimates.keys(), "Changed diagnostic input set")
        for name, row in estimates.items():
            need(previous[name]["panels"] == row["panels"], name)
            for a, b in zip(previous[name]["F"], row["F"], strict=True):
                need(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-13), name)
    for s in summaries:
        c = s["counts"]
        print(s["population"], s["cohort"], s["target"], f"{c['ordered']}/{c['pairs']} ordered;",
              f"{c['singleton_minimizers']}/{s['pdes']} unique minima;",
              f"{c.get('agrees_with_floating_order', 0)} floating confirmations")
    print("Reclassified all 24 trained certificates on the nine tolerance/ratio settings.")


if __name__ == "__main__":
    main()
