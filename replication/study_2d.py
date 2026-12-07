"""Reproduce the online decisions. This script does not read reference data."""

import argparse
import csv
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from statistics import median
from time import perf_counter

from modal_core import Problem, clear_geometry_caches
from select_modes_2d import certify, load_family
from surrogate_2d import train


HERE = Path(__file__).resolve().parent
CONTRASTS = (F(1, 10), F(1), F(10), F(100))
LOADS = ("constant", "linear_y", "split_y")
STRICT = F(3, 200)


def write_rows(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def settings():
    for tol in (F(3, 100), STRICT):
        yield "absolute", tol, {}
    yield "factor2", STRICT, dict(factor=2, witness_degree=7)
    for policy in ("greedy", "ascending", "smooth_only"):
        yield "p3_" + policy, STRICT, dict(max_degree=3, policy=policy, use_load_lift=False)


def benchmark(repeats):
    summaries, paths, moments = [], [], []
    for load in LOADS:
        loads = load_family(load)
        train_times = []
        for _ in range(repeats):
            clear_geometry_caches()
            start = perf_counter()
            model = train(loads)
            train_times.append(perf_counter() - start)
        for k in CONTRASTS:
            for setting, tol, opts in settings():
                key = dict(load=load, kappa=k, setting=setting, tolerance=tol)
                # The timing includes prediction, field validation, both error bounds,
                # scoring, selection, decision and the reported jump diagnostics.
                times = []
                for _ in range(repeats):
                    clear_geometry_caches()
                    start = perf_counter()
                    p = Problem(k, loads)
                    v = model.predict(k)
                    result = certify(p, v, tol, **opts)
                    times.append(perf_counter() - start)
                assert p.certificate_sq(v, result.correction) == result.upper_sq
                status = result.status
                if setting in ("absolute", "factor2"):
                    assert status == "certified"
                summaries.append(dict(**key, status=status, stage=result.trace[-1]["stage"],
                                      selected=" ".join(map(str, result.degrees)),
                                      interface_dofs=len(result.degrees), bulk_dofs=result.bulk_dofs,
                                      lift_dofs=result.load_lift_dofs, witness_dofs=result.witness_dofs,
                                      score_calls=result.score_calls, primal_terms=model.dofs,
                                      primal_value=result.primal_value, lower_sq=result.lower_sq,
                                      upper_sq=result.upper_sq, upper=sqrt(float(result.upper_sq)),
                                      repeats=repeats, training_sec=median(train_times),
                                      online_sec=median(times)))
                for step, record in enumerate(result.trace):
                    loc = dict(**key, step=step, stage=record["stage"], action=record["action"])
                    scores = record["scores"]
                    paths.append(dict(**loc, lower_sq=record["lower_sq"], upper_sq=record["upper_sq"],
                                      gain_sq=record["gain_sq"],
                                      scores=" ".join(f"{j}={x}" for j, x in scores)))
                    if "before_diagnostic" in record:
                        moments.append(dict(**loc, when="before_add", **record["before_diagnostic"]))
                    for diagnostic in record.get("final_diagnostics", []):
                        moments.append(dict(**loc, when="at_stop", **diagnostic))
        print(f"Finished {load}", flush=True)
    write_rows("study_2d.csv", summaries)
    write_rows("selection_path_2d.csv", paths)
    write_rows("selected_moments_2d.csv", moments)
    print(f"{len(summaries)} decisions, {len(paths)} steps, {len(moments)} moment diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.repeats)
