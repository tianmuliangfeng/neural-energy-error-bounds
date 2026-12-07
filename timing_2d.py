"""Three rotated cold-start timings of the same 24 certified decisions.

Run after study_2d.py, adaptive_fem_2d.py and direct_p_fem_2d.py. Only their
completed decision records are read, to check the returned exact certificates.
No reference PDE solution is loaded. Offline training is measured three times
per load; these same three observations recur on each row for that load.
"""

import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import adaptive_fem_2d
import direct_p_fem_2d
from modal_core import Problem, clear_geometry_caches
from select_modes_2d import certify, load_family
from surrogate_2d import train


HERE = Path(__file__).resolve().parent
METHODS = ("h_fem", "p_fem", "online")
REPEATS = 3


def expected_results(name, method):
    values = {}
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if method == "online":
                if row["setting"] != "absolute" or row["status"] != "certified":
                    continue
                eta = row["upper_sq"]
            else:
                if row["passed"] != "1":
                    continue
                eta = row["eta_sq"]
            key = (row["load"], F(row["kappa"]), F(row["tolerance"]))
            if key in values:
                raise ValueError(f"duplicate {method} reference record {key}")
            values[key] = F(eta)
    return values


def train_cold(load):
    times = []
    for _ in range(REPEATS):
        clear_geometry_caches()
        start = perf_counter_ns()
        model = train(load_family(load))
        times.append((perf_counter_ns()-start)/1e9)
    return model, times


def timed_call(method, model, kappa, tolerance, load):
    # The process and imports are shared, but every finite-element grid,
    # Gram matrix and polynomial moment cache starts fresh for each call.
    clear_geometry_caches()
    start = perf_counter_ns()
    if method == "online":
        problem = Problem(kappa, load_family(load))
        field = model.predict(kappa)
        result = certify(problem, field, tolerance)
        elapsed = (perf_counter_ns()-start)/1e9
        assert result.status == "certified"
        return elapsed, result.upper_sq
    if method == "p_fem":
        history = direct_p_fem_2d.run(kappa, tolerance, load, audit=False)
    else:
        history = adaptive_fem_2d.run(kappa, tolerance, load)
    elapsed = (perf_counter_ns()-start)/1e9
    assert history[-1]["passed"] == 1
    return elapsed, history[-1]["eta_sq"]


def main():
    expected = {
        "online": expected_results("study_2d.csv", "online"),
        "h_fem": expected_results("adaptive_fem_2d.csv", "h_fem"),
        "p_fem": expected_results("direct_p_fem_2d.csv", "p_fem"),
    }
    cases = [(load, k, tol) for load in direct_p_fem_2d.LOADS
             for k in direct_p_fem_2d.CONTRASTS for tol in direct_p_fem_2d.TOLERANCES]
    assert all(set(table) == set(cases) for table in expected.values())
    rows = []
    for load in direct_p_fem_2d.LOADS:
        model, training_times = train_cold(load)
        for case_id, key in enumerate(cases):
            name, kappa, tolerance = key
            if name != load:
                continue
            row = dict(load=load, kappa=kappa, tolerance=tolerance, repeats=REPEATS)
            observations = {method: [] for method in METHODS}
            observations["training"] = training_times
            for repetition in range(REPEATS):
                first = (case_id + repetition) % len(METHODS)
                order = METHODS[first:] + METHODS[:first]
                row[f"order_r{repetition+1}"] = " ".join(order)
                for method in order:
                    seconds, eta_sq = timed_call(method, model, kappa, tolerance, load)
                    assert eta_sq == expected[method][key]
                    row[f"{method}_eta_sq"] = eta_sq
                    observations[method].append(seconds)
            for method, times in observations.items():
                row[f"{method}_sec"] = median(times)
                for index, seconds in enumerate(times, 1):
                    row[f"{method}_r{index}_sec"] = seconds
            rows.append(row)
            print(f"{load:9} k={str(kappa):>4} tol={str(tolerance):>5}  "
                  f"h={row['h_fem_sec']:.4f}  p={row['p_fem_sec']:.4f}  "
                  f"online={row['online_sec']:.4f}s", flush=True)
    # Fix column order independently of which method led each rotation.
    names = ["load", "kappa", "tolerance", "repeats", "order_r1", "order_r2", "order_r3"]
    names += [f"{method}_eta_sq" for method in METHODS]
    for method in ("training", "online", "h_fem", "p_fem"):
        names.append(f"{method}_sec")
        names.extend(f"{method}_r{i}_sec" for i in range(1, REPEATS+1))
    with (HERE / "timing_2d.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"All {len(rows)*len(METHODS)*REPEATS} timed decisions reproduced exact certificates.")


if __name__ == "__main__":
    main()
