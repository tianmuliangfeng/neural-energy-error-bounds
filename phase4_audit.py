"""Pre-register the code identity, then independently audit completed phase-four runs."""

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import isclose, isfinite
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
LOCK = HERE / "phase4_lock.json"
RECEIPT = HERE / "phase4_holdout_receipt.json"


def protocol():
    return json.loads((HERE / "phase4_protocol.json").read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    """Transitive local Python imports, including deferred imports in functions."""
    files = {}
    pending = list(protocol()["inputs_to_freeze"])
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = HERE / name
        files[name] = digest(path)
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                local = HERE / (module.replace(".", "/") + ".py")
                if local.is_file():
                    pending.append(local.relative_to(HERE).as_posix())
    return dict(sorted(files.items()))


def store_once(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")


def freeze():
    """No overwrite or re-freeze after a holdout run. Identical reruns are harmless."""
    if LOCK.exists():
        return check_frozen()
    if any(HERE.glob("phase4_bench_holdout_*.csv")) or RECEIPT.exists():
        raise ValueError("Holdout data already exist without the original lock")
    store_once(LOCK, {"schema": 1, "sha256": inputs()})
    return check_frozen()


def check_frozen():
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    current = inputs()
    if locked != {"schema": 1, "sha256": current}:
        old = locked.get("sha256", {})
        changed = sorted(k for k in set(old) | set(current) if old.get(k) != current.get(k))
        raise ValueError(f"Frozen inputs changed: {', '.join(changed)}")
    return digest(LOCK)


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def case_set(config, dataset):
    key = {"dev": "development_kappas", "holdout": "holdout_kappas"}[dataset]
    return {(src, F(k)) for src in config["loads"] for k in config[key]}


def check_split(config):
    from surrogate_2d import TRAINING_KAPPAS

    train = set(map(F, config["model_training_kappas"]))
    dev, holdout = case_set(config, "dev"), case_set(config, "holdout")
    assert train == set(TRAINING_KAPPAS)
    assert len(holdout) == 9 and len(dev) == 12 and dev.isdisjoint(holdout)
    assert train.isdisjoint(k for _, k in dev | holdout)


def check_prediction_perturbations():
    """Post-run check on a prescribed development input and two non-Ritz fields."""
    from modal_core import Problem, primal_mode
    from phase4_solver import certify_prediction
    from reference_2d import energy_bounds
    from select_modes_2d import load_family
    from surrogate_2d import train

    name, k, tol = "split_y", F(10), F(protocol()["absolute_tolerance"])
    problem = Problem(k, load_family(name))
    base = train(problem.loads).predict(k)
    mode = primal_mode("left", 1, 1)
    records = []
    for delta in (F(0), F(1, 128), F(1, 4)):
        trial = dict(base)
        trial[mode] = trial.get(mode, F(0)) + delta
        result = certify_prediction(problem, trial, tol)
        val = problem.primal_value(trial)
        assert result["primal_value"] == val
        records.append((delta, val, result))
    s_lo, s_hi = energy_bounds(k, name)
    for delta, val, result in records:
        lo, hi = s_lo+val, s_hi+val
        lower, upper = F(result["lower_sq"]), F(result["upper_sq"])
        assert lower <= lo <= hi <= upper
        if result["status"] == "certified":
            assert upper <= tol**2 and upper <= 4*lower
        if lo > tol**2:
            assert result["status"] != "certified"
        print(f"delta={delta}, route={result['route']}, status={result['status']}, "
              f"true error in [{float(max(F(0),lo))**.5:.8g},{float(hi)**.5:.8g}]")


def audit_certificates(config, runs):
    """Build fresh trials; only here open the independent PDE reference."""
    from modal_core import Problem, trial_basis
    from reference_2d import energy_bounds
    from select_modes_2d import load_family
    from surrogate_2d import ritz_label, train

    models, values, energies, seen = {}, {}, {}, {}
    for r in runs:
        name, k, method = r["load"], F(r["kappa"]), r["method"]
        source = load_family(name)
        key = (name, k)
        trial_key = (*key, int(r["trial_degree"])) if method == "direct_p" else (*key, "model")
        if trial_key not in values:
            problem = Problem(k, source)
            if method == "direct_p":
                trial = ritz_label(k, source, trial_basis(trial_key[-1]))
            else:
                if name not in models:
                    models[name] = train(source)
                trial = models[name].predict(k)
            values[trial_key] = problem.primal_value(trial)
        if key not in energies:
            energies[key] = energy_bounds(k, name)
        val = F(r["primal_value"])
        assert val == values[trial_key], (trial_key, method)
        lo, hi = (s+val for s in energies[key])
        lower, upper = F(r["lower_sq"]), F(r["upper_sq"])
        assert 0 <= lower <= lo <= hi <= upper, (method, key, lower, lo, hi, upper)
        tol = F(config["absolute_tolerance"])
        assert tol == F(r["tolerance"])
        if method == "candidate":
            before_lo, before_hi = F(r["candidate_screened_lower_sq"]), F(r["candidate_screened_upper_sq"])
            assert 0 <= before_lo <= lower <= upper <= before_hi
            assert F(r["candidate_target_sq"]) == min(4*before_lo, tol**2)
        if r["status"] == "certified":
            assert upper <= tol**2 and upper <= config["maximum_effectivity"]**2 * lower
        elif r["status"] == "above_tolerance":
            assert lower > tol**2
        elif r["status"] == "tolerance_only":
            assert upper <= tol**2
        decision = (r["route"], r["status"], lower, upper, val)
        assert seen.setdefault((method, key), decision) == decision
    for name, k in energies:
        # The lean implementation removes diagnostics; its actual bounds and
        # status must equal the existing full baseline on the identical trial.
        assert seen["global",(name,k)][1:] == seen["global_lean",(name,k)][1:]
    return Counter((m, outcome[1]) for (m, key), outcome in seen.items())


def audit_runs(config, dataset, runs, lock_sha):
    expected = case_set(config, dataset)
    methods, regimes = config["methods"], config["regimes"]
    reps = config["repetitions"]
    n = len(expected)
    assert len(runs) == len(methods)*len(regimes)*reps*n
    groups = defaultdict(list)
    for r in runs:
        assert r["dataset"] == dataset and r["regime"] in regimes and r["method"] in methods
        if dataset == "holdout":
            assert r["lock_sha256"] == lock_sha
        base = (r["regime"], int(r["round"]), r["method"])
        groups[base].append(r)
        times = [float(r[f]) for f in ("train_sec", "prepare_sec", "certify_sec", "total_sec")]
        assert all(isfinite(t) and t >= 0 for t in times) and times[-1] > 0
        assert isclose(sum(times[:3]), times[-1], rel_tol=1e-7, abs_tol=1e-8)
        if r["method"] == "candidate":
            stages = ("lifted", "witness", "screen", "local", "mirror", "fallback")
            inside = [float(r[f"candidate_{part}_sec"]) for part in stages]
            assert all(isfinite(t) and t >= 0 for t in inside)
            assert sum(inside) <= times[2]+1e-9
            for marker, duration in zip(("+strip", "+mirror", "+global"), inside[3:]):
                assert (marker in r["route"]) == (duration > 0)
    rounds = sorted({int(r["round"]) for r in runs})
    assert rounds == list(range(1, reps+1))
    for regime in regimes:
        for ri in rounds:
            orders = []
            for method in methods:
                rr = groups[regime, ri, method]
                assert {(r["load"], F(r["kappa"])) for r in rr} == expected
                expected_slots = {0} if regime == "single" else set(range(n))
                assert len(rr) == n and {int(r["case_slot"]) for r in rr} == expected_slots
                orders.append([(r["load"], F(r["kappa"])) for r in
                               sorted(rr, key=lambda r: int(r["case_slot"]))])
                counts = Counter(r["load"] for r in rr if int(r["trained"]))
                if method == "direct_p" or regime == "reuse":
                    assert not counts
                else:
                    each = n//len(config["loads"]) if regime == "single" else 1
                    assert counts == {src: each for src in config["loads"]}
            assert all(order == orders[0] for order in orders)
            for i in range(n):
                slots = [int(sorted(groups[regime, ri, method], key=lambda r: int(r["case_slot"]))[i]["method_slot"])
                         for method in methods]
                assert len(set(slots)) == len(methods)
        for method in methods:
            for case in expected:
                slots = [int(r["method_slot"]) for ri in rounds for r in groups[regime, ri, method]
                         if (r["load"], F(r["kappa"])) == case]
                assert len(set(slots)) == len(methods)
    return groups


def audit_aggregates(config, dataset, groups, batches, summary, lock_sha):
    expected = case_set(config, dataset)
    by_key = defaultdict(list)
    for b in batches:
        assert b["dataset"] == dataset
        if dataset == "holdout":
            assert b["lock_sha256"] == lock_sha
        key = (b["regime"], int(b["round"]), b["method"])
        by_key[key].append(b)
    assert by_key.keys() == groups.keys()
    round_totals = {}
    for key, runs in groups.items():
        batches_here = by_key[key]
        assert len(batches_here) == (len(expected) if key[0] == "single" else 1)
        known = {f"{r['load']}@{r['kappa']}": r for r in runs}
        encountered = []
        for b in batches_here:
            order = b["order"].split()
            rows = [known[item] for item in order]
            encountered.extend(order)
            assert len(rows) == int(b["cases"]) and all(r["method_slot"] == b["method_slot"] for r in rows)
            assert [int(r["case_slot"]) for r in rows] == list(range(len(rows)))
            for field in ("train_sec", "prepare_sec", "certify_sec"):
                assert isclose(float(b[field]), sum(float(r[field]) for r in rows), rel_tol=1e-12)
            elapsed = float(b["elapsed_sec"])
            assert isfinite(elapsed) and elapsed+1e-9 >= sum(float(r["total_sec"]) for r in rows)
        assert Counter(encountered) == {token: 1 for token in known}
        round_totals[key] = sum(float(b["elapsed_sec"]) for b in batches_here)
    assert len(summary) == len(config["methods"])*len(config["regimes"])
    medians = {}
    for s in summary:
        key = (s["regime"], s["method"])
        assert key not in medians and s["dataset"] == dataset
        if dataset == "holdout":
            assert s["lock_sha256"] == lock_sha
        assert int(s["repeats"]) == config["repetitions"] and int(s["cases"]) == len(expected)
        vals = []
        for ri in range(1, config["repetitions"]+1):
            elapsed = round_totals[key[0],ri,key[1]]
            assert isclose(float(s[f"round_{ri}_sec"]), elapsed, rel_tol=1e-12)
            vals.append(elapsed)
        for name, fn in (("min", min), ("max", max), ("median", median)):
            assert isclose(float(s[f"{name}_sec"]), fn(vals), rel_tol=1e-12)
        medians[key] = median(vals)
    for regime in config["regimes"]:
        case_times = defaultdict(list)
        for (kind, ri, method), rr in groups.items():
            if kind == regime:
                for r in rr:
                    case_times[method, r["load"], F(r["kappa"])].append(float(r["total_sec"]))
        for other in config["methods"]:
            if other == "candidate":
                continue
            ratios = [round_totals[regime,i,other] / round_totals[regime,i,"candidate"]
                      for i in range(1, config["repetitions"]+1)]
            ratio = medians[regime,other]/medians[regime,"candidate"]
            per_case = [median(case_times[other,src,k])/median(case_times["candidate",src,k])
                        for src,k in expected]
            print(f"{dataset} {regime} {other}/candidate={ratio:.4f} "
                  f"paired range [{min(ratios):.4f},{max(ratios):.4f}], "
                  f"candidate faster {sum(x>1 for x in ratios)}/{len(ratios)} rounds, "
                  f"{sum(x>1 for x in per_case)}/{len(per_case)} case medians")


def audit(dataset):
    if not __debug__:
        raise RuntimeError("Run the audit with Python assertions enabled")
    config = protocol()
    check_split(config)
    lock_sha = check_frozen() if dataset == "holdout" else ""
    paths = {key: HERE / f"phase4_bench_{dataset}_{key}.csv" for key in ("runs","batches","summary")}
    hashes = {path.name: digest(path) for path in paths.values()}
    evidence = {"algorithm_lock_sha256": lock_sha, "benchmark_sha256": hashes}
    if dataset == "holdout" and RECEIPT.exists():
        assert json.loads(RECEIPT.read_text(encoding="utf-8")) == evidence
    records = {key: read_csv(path.name) for key, path in paths.items()}
    groups = audit_runs(config, dataset, records["runs"], lock_sha)
    audit_aggregates(config, dataset, groups, records["batches"], records["summary"], lock_sha)
    outcomes = audit_certificates(config, records["runs"])
    print(f"{dataset}: audited {len(records['runs'])} decisions, unique statuses {dict(outcomes)}")
    if dataset == "holdout" and not RECEIPT.exists():
        assert hashes == {p.name:digest(p) for p in paths.values()} and lock_sha == check_frozen()
        store_once(RECEIPT, evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "audit", "perturb"))
    parser.add_argument("dataset", nargs="?", choices=("dev", "holdout"))
    args = parser.parse_args()
    if args.action == "audit":
        if not args.dataset:
            parser.error("Specify the dataset to audit")
        audit(args.dataset)
    elif args.dataset:
        parser.error("Only audit accepts a dataset")
    elif args.action == "perturb":
        check_prediction_perturbations()
    else:
        print(freeze() if args.action == "freeze" else check_frozen())
