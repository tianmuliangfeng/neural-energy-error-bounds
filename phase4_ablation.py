"""Development-only timing of certification with 12 predictions already given.

Four rotated cold batches, each immediately followed by another pass on the
same 12 inputs. All methods start each cold batch with empty geometry caches.
Training, producing predictions, output files and the final consistency check
are outside the clocks. This experiment is separate from phase4_bench.py.
"""

import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter

from modal_core import Problem, clear_geometry_caches
import phase4_core as core
import phase4_residual as residual
import phase4_solver as solver
from phase3_local import clear_local_caches
from select_modes_2d import certify as full_global, load_family
from surrogate_2d import train


HERE = Path(__file__).resolve().parent
KAPPAS = (F(1, 10), F(1), F(10), F(100))
LOADS = ("constant", "linear_y", "split_y")
METHODS = ("main", "mirror6", "global8", "ungated_strip", "enriched_lower")
TOL = F(3, 200)
STAGES = ("prepare_sec", "value_sec", "lifted_sec", "witness_sec", "screen_sec",
          "extra_witness_sec", "local_sec", "mirror_sec", "fallback_sec")


def compare_variant(method, problem, trial, model):
    data = {key: 0.0 for key in STAGES}
    data.update(global_modes=0, local_modes=0, new_block_dofs=0, enriched_did_stop=0)
    status = solver.decision
    clock = perf_counter()
    if method == "mirror6":
        value = core.primal_energy_value(problem, trial)
        data["value_sec"] = perf_counter() - clock
        upper = lower = None
        route = ""
    else:
        cells, jump, value = residual.split_fields(problem, trial)
        fields, upper = residual.local_lift(cells, jump)
        stamp = perf_counter()
        data["lifted_sec"] = stamp - clock
        test = residual.witness(cells, jump)
        lower = test["squared"]
        target = min(TOL**2, 4*lower)
        clock = perf_counter()
        data["witness_sec"] = clock - stamp
        route = "residual"
        if status(upper, lower, TOL) == "undecided":
            steps = 8 if method == "global8" else 2
            upper, count = residual.relax_flux(cells, fields, upper, target, max_modes=steps)
            data["global_modes"] = count
        data["screen_sec"] = perf_counter() - clock
        if method == "enriched_lower" and status(upper, lower, TOL) == "undecided":
            clock = perf_counter()
            small = residual.witness(cells, jump, strip=True)
            combined = residual.enriched_lower(cells, test, small)
            if combined < max(lower, small["squared"]):
                raise ArithmeticError("Combined primal subspace lost a lower bound")
            data.update(before_extra_lower_sq=lower, strip_witness_sq=small["squared"],
                        enriched_lower_sq=combined)
            lower = combined
            target = min(TOL**2, 4*lower)
            data["enriched_did_stop"] = int(status(upper, lower, TOL) != "undecided")
            data["extra_witness_sec"] = perf_counter() - clock
            route += "+enriched"
        if method != "global8" and status(upper, lower, TOL) == "undecided":
            if method == "ungated_strip" or upper <= solver.LOCAL_GAP_RATIO_SQ*target:
                clock = perf_counter()
                upper, count = residual.relax_flux(cells, fields, upper, target,
                                                   max_modes=1, strip=True)
                data["local_modes"] = count
                data["local_sec"] = perf_counter() - clock
                route += "+strip"

    if upper is None or status(upper, lower, TOL) == "undecided":
        clock = perf_counter()
        folded = core.bounds(problem, trial, model, primal_value=value)
        if folded["status"] == "bounded":
            upper = folded["upper_sq"] if upper is None else min(upper, folded["upper_sq"])
            lower = folded["lower_sq"] if lower is None else max(lower, folded["lower_sq"])
            data["new_block_dofs"] = folded["new_primal_dofs"] + folded["new_flux_dofs"]
        data["mirror_sec"] = perf_counter() - clock
        route = f"{route}+mirror" if route else "mirror"
    if upper is None or status(upper, lower, TOL) == "undecided":
        clock = perf_counter()
        backup = full_global(problem, trial, TOL, factor=2, witness_degree=7)
        upper = backup.upper_sq if upper is None else min(upper, backup.upper_sq)
        lower = backup.lower_sq if lower is None else max(lower, backup.lower_sq)
        data["fallback_sec"] = perf_counter() - clock
        route += "+global"
    if not 0 <= lower <= upper:
        raise ArithmeticError("Invalid energy enclosure")
    return dict(**data, route=route, status=status(upper, lower, TOL), primal_value=value,
                lower_sq=lower, upper_sq=upper)


def rotate(items, offset):
    index = offset % len(items)
    return items[index:] + items[:index]


def run_method(method, round_index, slot, orders, given):
    # Training has populated shared modal caches. Reset each one, regardless
    # of whether this method uses it. Fresh Problem instances prevent reuse
    # of per-case Gram data and energies across either regime.
    solver.clear_caches()
    clear_local_caches()
    clear_geometry_caches()
    # Both the production solver and the variants now own empty model
    # handles. Every actual half-block solve stays inside the clocks.
    model = None if method == "main" else core.prepare(6)
    rows, batches = [], []
    for regime, order in zip(("cold_batch", "reuse_batch"), orders):
        start = perf_counter()
        batch = []
        for case_slot, (name, k) in enumerate(order):
            loads, trial = given[name, k]
            begin = perf_counter()
            problem = Problem(k, loads)
            prepared = perf_counter()
            data = (solver.certify_prediction(problem, trial, TOL) if method == "main"
                    else compare_variant(method, problem, trial, model))
            end = perf_counter()
            route = data["route"]
            row = dict(round=round_index+1, method_slot=slot, method=method, regime=regime,
                       case_slot=case_slot, load=name, kappa=k, status=data["status"], route=route,
                       lower_sq=data["lower_sq"], upper_sq=data["upper_sq"], primal_value=data["primal_value"],
                       total_sec=end-begin, **{key: data.get(key, 0.0) for key in STAGES})
            row["prepare_sec"] = prepared-begin
            row.update(global_modes=data["global_modes"], local_modes=data["local_modes"],
                       mirror_calls=int("mirror" in route), strip_calls=int("strip" in route),
                       fallback_calls=int("global" in route), enriched_calls=int("enriched" in route),
                       enriched_did_stop=data.get("enriched_did_stop", 0),
                       new_block_dofs=data["new_block_dofs"])
            for key in ("before_extra_lower_sq", "strip_witness_sq", "enriched_lower_sq"):
                row[key] = data.get(key, "")
            batch.append(row)
        elapsed = perf_counter()-start
        rows.extend(batch)
        batches.append(dict(round=round_index+1, method_slot=slot, method=method, regime=regime,
                            cases=len(batch), certified=sum(r["status"] == "certified" for r in batch),
                            total_sec=elapsed, **{key: sum(r[key] for r in batch) for key in STAGES},
                            **{key: sum(r[key] for r in batch) for key in
                               ("global_modes", "local_modes", "mirror_calls", "strip_calls",
                                "fallback_calls", "enriched_calls", "enriched_did_stop", "new_block_dofs")}))
    return rows, batches


def check(rows, given):
    # A higher-order enclosure is a reference consistency check, not an
    # independent exact PDE solution. No reference files are opened.
    model = core.prepare(8)
    checks = {}
    for key, (loads, trial) in given.items():
        problem = Problem(key[1], loads)
        value = problem.primal_value(trial)
        checks[key] = core.bounds(problem, trial, model, primal_value=value)
    repeated = {}
    for row in rows:
        key = row["load"], row["kappa"]
        ref = checks[key]
        lower, upper = row["lower_sq"], row["upper_sq"]
        assert row["primal_value"] == ref["primal_value"]
        assert lower <= ref["upper_sq"] and ref["lower_sq"] <= upper
        assert row["status"] == solver.decision(upper, lower, TOL)
        pair = repeated.setdefault((row["method"], key), (lower, upper, row["route"]))
        assert pair == (lower, upper, row["route"])
        if row["regime"] == "reuse_batch":
            assert row["new_block_dofs"] == 0


def write_csv(name, rows):
    path = HERE / f"phase4_ablation_{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    given = {}
    for name in LOADS:
        loads = load_family(name)
        trained = train(loads)
        for k in KAPPAS:
            given[name, k] = loads, trained.predict(k)
    cases = [(name, k) for k in KAPPAS for name in LOADS]
    rows, batches = [], []
    for n in range(4):
        cold = rotate(cases, 3*n + n % 3)
        reuse = rotate(list(reversed(cold)), 1)
        for slot, method in enumerate(rotate(METHODS, n)):
            calls, times = run_method(method, n, slot, (cold, reuse), given)
            rows.extend(calls)
            batches.extend(times)
        print(f"Development certification-only round {n+1}/4", flush=True)
    check(rows, given)
    summary = []
    for method in METHODS:
        for regime in ("cold_batch", "reuse_batch"):
            group = [r for r in batches if (r["method"], r["regime"]) == (method, regime)]
            assert len(group) == 4
            metadata = {"round", "method_slot", "method", "regime", "cases"}
            metrics = {key: median(r[key] for r in group) for key in group[0] if key not in metadata}
            summary.append(dict(method=method, regime=regime, repetitions=4, cases=12, **metrics))
            print(method, regime, f"{metrics['total_sec']*1000:.2f} ms",
                  f"certified={metrics['certified']:g}/12")
    write_csv("runs", rows)
    write_csv("batches", batches)
    write_csv("summary", summary)


if __name__ == "__main__":
    main()
