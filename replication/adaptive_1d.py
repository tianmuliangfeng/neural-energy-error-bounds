"""Exact-arithmetic adaptive Ritz experiment for Question 3 (Python 3.10+).

Run "python adaptive_1d.py" to regenerate adaptive_1d.csv beside this file.
We solve -(a u')'=f on (0,1), u(0)=u(1)=0. The initial quarter mesh
resolves both the material and load. Each run forms its own certificate,
marks a minimum-cardinality set carrying half its square, and stops at
eta <= 1/32. The two runs differ only in how they minimize the Ritz energy
on the new space. In one dimension the fixed ReLU hat features span P1.
The baseline rebuilds the full tridiagonal system, without warm starts.

CSV work counts are cumulative for each method, through its current
estimate. They count local assembly contributions, interior unknowns in
Thomas solves, closed-form new feature updates, calibration integrals
(once per run), interpolations, and element indicator integrals. Sorting,
mesh bookkeeping and rational operand sizes are not timings. The exact
reference error is evaluated only in a separate post-run verification pass.
"""

import csv
import argparse
from bisect import bisect_left
from dataclasses import asdict, dataclass
from fractions import Fraction as Q
from math import sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns


TOL = Q(1, 32)
ZERO = Q(0)
ONE = Q(1)


@dataclass(frozen=True)
class Cell:
    left: Q
    right: Q
    a: Q
    f: Q
    primitive: Q  # F(left), F(x)=integral_0^x f

    @property
    def h(self):
        return self.right - self.left


@dataclass
class Work:
    assembled_elements: int = 0
    global_solves: int = 0
    solved_unknowns: int = 0
    hat_updates: int = 0
    resistance_segments: int = 0
    window_moment_segments: int = 0
    window_interpolations: int = 0
    indicator_segments: int = 0


def initial_mesh():
    cells, primitive = [], ZERO
    for i, (a, f) in enumerate([(13, 1), (13, -2), (1, 8), (1, 1)]):
        cell = Cell(Q(i, 4), Q(i + 1, 4), Q(a), Q(f), primitive)
        cells.append(cell)
        primitive += cell.f * cell.h
    return cells


def half_resistance_window(cells, work):
    full = sum(c.h / c.a for c in cells)
    work.resistance_segments += len(cells)
    target, remaining, moment = full / 2, full / 2, ZERO
    for c in cells:
        length = min(c.h, c.a * remaining)
        moment += length * (c.primitive + c.f * length / 2) / c.a
        work.window_moment_segments += 1
        remaining -= length / c.a
        if remaining == 0:
            return c.left + length, target, moment
    raise AssertionError("window not found")


def galerkin_solve(cells, work):
    # Elementwise P1 assembly including the two endpoint rows.
    n = len(cells)
    diag = [ZERO] * (n + 1)
    off = [ZERO] * n
    rhs = [ZERO] * (n + 1)
    for j, c in enumerate(cells):
        k, load = c.a / c.h, c.f * c.h / 2
        diag[j] += k
        diag[j + 1] += k
        off[j] = -k
        rhs[j] += load
        rhs[j + 1] += load
    work.assembled_elements += n
    work.global_solves += 1
    work.solved_unknowns += n - 1
    # Eliminate on the interior, with prescribed zero endpoint values.
    for j in range(2, n):
        ratio = off[j - 1] / diag[j - 1]
        diag[j] -= ratio * off[j - 1]
        rhs[j] -= ratio * rhs[j - 1]
    values = [ZERO] * (n + 1)
    for j in range(n - 1, 0, -1):
        values[j] = (rhs[j] - off[j] * values[j + 1]) / diag[j]
    nodes = [c.left for c in cells] + [cells[-1].right]
    return dict(zip(nodes, values))


def local_errors(cells, values, constant):
    result = []
    for c in cells:
        slope = (values[c.right] - values[c.left]) / c.h
        d0 = constant - c.primitive - c.a * slope
        d1 = d0 - c.f * c.h
        # Exact integral of a line squared, including unequal endpoint signs.
        result.append(c.h * (d0*d0 + d0*d1 + d1*d1) / (3*c.a))
    return result


def estimate(cells, values, window, work):
    xw, resistance, moment = window
    j = bisect_left(cells, xw, key=lambda c: c.right)
    c = cells[j]
    v_at_w = values[c.left] + (xw - c.left) * (values[c.right] - values[c.left]) / c.h
    constant = (v_at_w - values[ZERO] + moment) / resistance
    work.window_interpolations += 1
    work.indicator_segments += len(cells)
    return local_errors(cells, values, constant)


def mark(local):
    total, selected, accumulated = sum(local), set(), ZERO
    # Sorted indices break ties by left endpoint.
    for i in sorted(range(len(local)), key=lambda j: (-local[j], j)):
        selected.add(i)
        accumulated += local[i]
        if 2 * accumulated >= total:
            break
    return selected


def refine(cells, values, selected, method, work):
    result = []
    new_values = values.copy() if method == "relu_ritz" else {}
    for j, c in enumerate(cells):
        if j not in selected:
            result.append(c)
            continue
        mid = (c.left + c.right) / 2
        result.extend((Cell(c.left, mid, c.a, c.f, c.primitive),
                       Cell(mid, c.right, c.a, c.f, c.primitive + c.f * c.h / 2)))
        if method == "relu_ritz":
            # The new height-one hat is energy-orthogonal to the old space:
            # int f*hat=f*h/2 and int a*hat'^2=4*a/h.
            alpha = c.f * c.h**2 / (8 * c.a)
            new_values[mid] = (values[c.left] + values[c.right]) / 2 + alpha
            work.hat_updates += 1
    if method == "p1_reassemble":
        new_values = galerkin_solve(result, work)
    return result, new_values


def run(method):
    cells, work, history = initial_mesh(), Work(), []
    window = half_resistance_window(cells, work)
    values = galerkin_solve(cells, work)
    while True:
        local = estimate(cells, values, window, work)
        eta2 = sum(local)
        stop = eta2 <= TOL**2
        selected = set() if stop else mark(local)
        row = dict(method=method, iteration=len(history), elements=len(cells),
                   marked=len(selected), accepted=int(stop), eta2_exact=str(eta2),
                   eta=sqrt(float(eta2)), **asdict(work))
        history.append((cells, values, eta2, row))
        if stop:
            return history
        cells, values = refine(cells, values, selected, method, work)


def verify_and_write():
    histories = [run(method) for method in ("relu_ritz", "p1_reassemble")]
    assert len(histories[0]) == len(histories[1])
    for first, second in zip(*histories):
        assert first[:3] == second[:3], "independent Ritz solutions differ"
    coarse = initial_mesh()
    resistance = sum(c.h / c.a for c in coarse)
    moment = sum(c.h * (c.primitive + c.f*c.h/2) / c.a for c in coarse)
    reference_constant = moment / resistance
    rows = []
    for history in histories:
        for cells, values, eta2, row in history:
            err2 = sum(local_errors(cells, values, reference_constant))
            # Independent variance formula for the fitted P1 Ritz projection.
            assert err2 == sum(c.f**2 * c.h**3 / (12*c.a) for c in cells)
            assert err2 <= eta2 <= 2 * err2
            row.update(error2_exact=str(err2), error=sqrt(float(err2)),
                       effectivity=sqrt(float(eta2 / err2)))
            rows.append(row)
    output = Path(__file__).with_suffix(".csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["accepted"]:
            print(row)


def time_to_certificate(repetitions):
    """Time complete adaptive runs, excluding the post-run reference check and CSV."""
    methods = ("relu_ritz", "p1_reassemble")
    samples = {name: [] for name in methods}
    for method in methods:
        run(method)
    for i in range(repetitions):
        for method in (methods if i % 2 == 0 else reversed(methods)):
            start = perf_counter_ns()
            result = run(method)
            elapsed = perf_counter_ns() - start
            assert result[-1][3]["accepted"]
            samples[method].append(elapsed / 1e6)
    for method in methods:
        print(f"{method}: median {median(samples[method]):.3f} ms over {repetitions} runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true", help="also time 31 runs per method")
    args = parser.parse_args()
    verify_and_write()
    if args.timing:
        time_to_certificate(31)
