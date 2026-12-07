"""Direct two-patch Qp Ritz solve with a full Qp stream reconstruction.

Start at p=2, increase p uniformly on the two quadrilateral elements, and
reuse every preceding projection factor. Cold starts between benchmark cases
and timing repetitions. The standard square loads match adaptive_fem_2d.py.
"""

import argparse
import csv
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from statistics import median
from time import perf_counter

from modal_core import Mode, Problem, Projection, clear_geometry_caches, primal_mode, stream_mode


CONTRASTS = (F(1, 10), F(1), F(10), F(100))
TOLERANCES = (F(3, 100), F(3, 200))
LOADS = ("constant", "linear_y", "split_y")


def source(name):
    if name == "constant":
        return (Mode((1,), (1,), (1,)),)
    if name == "linear_y":
        return (Mode((1,), (1,), (0, 2)),)
    if name == "split_y":
        return (Mode((1,), (0,), (1,)), Mode((0,), (1,), (0, 2)))
    raise ValueError(f"unknown load {name}")


def raise_primal(primal, degree):
    # The x interface trace must be shared; y edge traces vanish in the primal.
    for j in range(1, degree):
        if degree == 2 or j == degree-1:
            primal.add(primal_mode("hat", 0, j))
        for i in range(1, degree):
            if max(i, j) == degree-1:
                for side in ("left", "right"):
                    primal.add(primal_mode(side, i, j))
    assert len(primal.modes) == (2*degree-1)*(degree-1)


def raise_dual(dual, degree):
    # A global Qp background plus all (x-1/2)_+^i traces spans continuous
    # two-piece Qp, and removing the constant makes the curl norm definite.
    for i in range(degree+1):
        for j in range(degree+1):
            if (i or j) and (degree == 2 or max(i, j) == degree):
                dual.add(stream_mode("global", i, j))
                if i:
                    dual.add(stream_mode("hinge", i, j))
    assert len(dual.modes) == (2*degree+1)*(degree+1)-1


def raise_order(primal, dual, degree):
    raise_primal(primal, degree)
    raise_dual(dual, degree)


def run(kappa, tolerance, load="constant", audit=False):
    kappa, tolerance = F(kappa), F(tolerance)
    if kappa <= 0 or tolerance <= 0:
        raise ValueError("kappa and tolerance must be positive")
    clear_geometry_caches()
    start = perf_counter()
    problem = Problem(kappa, source(load))
    primal = Projection(problem.inner, problem.load)
    dual = Projection(lambda a, b: problem.inner(a, b, True), problem.dual_rhs)
    original_dual = problem.tau_sq()
    history = []
    degree = 2
    while True:
        raise_order(primal, dual, degree)
        dual_energy = original_dual - dual.captured
        eta_sq = dual_energy - primal.captured
        assert eta_sq >= 0
        if history:
            assert eta_sq <= history[-1]["eta_sq"]
        passed = eta_sq <= tolerance**2
        if passed:
            # Include returning both polynomial fields in the benchmarked work.
            approximation = primal.coefficients()
            stream = dual.coefficients()
        history.append(dict(load=load, kappa=kappa, tolerance=tolerance, degree=degree,
                            primal_dofs=len(primal.modes), dual_dofs=len(dual.modes),
                            primal_score=primal.captured, dual_energy=dual_energy,
                            eta_sq=eta_sq, eta=sqrt(float(eta_sq)), passed=int(passed),
                            elapsed_sec=perf_counter()-start))
        if passed:
            if audit:
                assert problem.primal_value(approximation) == -primal.captured
                assert problem.certificate_sq(approximation, stream) == eta_sq
            return history
        degree += 1


def reference_check(records, reference):
    with reference.open(encoding="utf-8", newline="") as inp:
        bounds = {(r["load"], F(r["kappa"])): (F(r["energy_lower"]), F(r["energy_upper"]))
                  for r in csv.DictReader(inp)}
    for row in records:
        lo, hi = bounds[row["load"], F(row["kappa"])]
        primal, dual = F(row["primal_score"]), F(row["dual_energy"])
        assert primal <= lo <= hi <= dual
        assert dual-primal == F(row["eta_sq"])
        assert int(row["passed"]) == (F(row["eta_sq"]) <= F(row["tolerance"])**2)
    print(f"Independent compliance enclosures checked on {len(records)} order levels.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", choices=LOADS, nargs="+", default=LOADS)
    parser.add_argument("--kappa", type=F, nargs="+", default=CONTRASTS)
    parser.add_argument("--tolerance", type=F, nargs="+", default=TOLERANCES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".csv"))
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("reference_2d.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one timing repeat is required")
    all_rows = []
    for load in args.load:
        for kappa in args.kappa:
            for tol in args.tolerance:
                runs = [run(kappa, tol, load, audit=(k == 0)) for k in range(args.repeats)]
                assert all(len(h) == len(runs[0]) for h in runs)
                for histories in zip(*runs):
                    row = dict(histories[0])
                    key = {k: v for k, v in row.items() if k != "elapsed_sec"}
                    assert all(all(h[k] == v for k, v in key.items()) for h in histories)
                    times = [h["elapsed_sec"] for h in histories]
                    row.update(elapsed_sec=median(times), repeats=args.repeats,
                               min_sec=min(times), max_sec=max(times))
                    all_rows.append(row)
                last = all_rows[-1]
                print(f"{load} k={kappa} tol={float(tol):.3f} p={last['degree']} "
                      f"eta={last['eta']:.7f} median={last['elapsed_sec']:.3f}s", flush=True)
    # Validation occurs after all adaptation and timing runs.
    reference_check(all_rows, args.reference)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
