"""Run the validated Hermite integrator on the physical network functional."""
import argparse
from fractions import Fraction as F
from heapq import heappop
import json
from math import ceil, isfinite
from pathlib import Path
import sys
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from completion_cert import decode
from completion_load import projected_modes
from completion_quadrature import Integration, hermite_rule
from phase5_data import DiffusionCase
from phase5_integral import clear_caches as clear_interpolation_rule
from phase6_integral import children
from phase8_cert import resistance


class ReciprocalIntegration(Integration):
    """Exact f=1/(1+x+y) and analytic Taylor bounds in either coordinate."""

    def __init__(self, case, net, coordinate, **kwargs):
        if coordinate == "physical":
            self.slopes = (F(1), F(1))
            self.offsets = (F(0), F(0))
        else:
            r = resistance(case)
            self.slopes = (r, case.kappa*r)
            self.offsets = (F(0), case.interface*(1-case.kappa))
        super().__init__(case, net, coordinate, **kwargs)

    def physical_x(self, t, right):
        return self.offsets[right] + self.slopes[right]*t

    def insert(self, rect, right):
        # Integration constructs its first panel in __init__. Install this
        # instance's source bound before the first directional jet is built.
        if self.mesh_visits == 0:
            self.jets.forcing_jet = self.forcing_jet
        super().insert(rect, right)

    def forcing_jet(self, rect, right, axis):
        t0, t1, y0, y1 = rect
        d = 1 + self.physical_x(t0, right) + y0
        h = self.slopes[right]*(t1-t0) if axis == 0 else y1-y0
        # The normalized coefficients at every point are bounded by
        # (1/d)*(h/d)^k, including the sign-changing odd derivatives.
        value = self.unit/d
        ratio = h/d
        bounds = []
        for _ in range(self.jets.order + 1):
            bounds.append(ceil(value))
            value *= ratio
        return bounds

    def force(self, x, y, right):
        key = right, x
        if key not in self.xforces:
            self.xforces[key] = 1 + self.physical_x(x, right)
        return self.dy.point(1/(self.xforces[key] + y))


def integral_on_mesh(integration, deadline):
    """Return a complete rigorous enclosure or keep new panel values in cache."""
    lower = upper = 0
    for _, right, rect, _ in integration.queue:
        key = right, rect
        if key not in integration.measured:
            if perf_counter() >= deadline:
                return None
            integration.measured[key] = integration.panel(rect, right)
        lo, hi = integration.measured[key]
        lower += lo
        upper += hi
    return (F(lower, integration.unit) - integration.radius,
            F(upper, integration.unit) + integration.radius)


def counters(integration, start):
    return {
        "cells": len(integration.queue),
        "box_evaluations": integration.mesh_visits,
        "quadrature_panels": integration.quad_panels,
        "point_evaluations": integration.nodes,
        "seconds": perf_counter() - start,
    }


def run(weight_path, widths, max_cells, max_seconds, *, bits=70, gauss_nodes=6):
    """Report each decreasing width at its first proven hit in one traversal.

    Time includes cold rule construction and decoding. An indivisible bootstrap
    on both materials guarantees a valid terminal certificate. After bootstrap
    the timer is checked between mesh splits and between quadrature panels.
    """
    targets = [F(w) for w in widths]
    if not targets or min(targets) <= 0 or any(
            a <= b for a, b in zip(targets, targets[1:])):
        raise ValueError("Widths must be positive and strictly decreasing")
    if type(max_cells) is not int or max_cells < 2 or not (
            isfinite(max_seconds) and max_seconds > 0):
        raise ValueError("Need at least two cells and a positive finite time budget")

    start = perf_counter()
    deadline = start + max_seconds
    hermite_rule.cache_clear()
    clear_interpolation_rule()
    a, k, load, net, coordinate, digest = decode(weight_path)
    if load not in ("constant", "reciprocal"):
        raise ValueError("Comparison supports the constant and reciprocal source")
    # The nonpolynomial subclass supplies its own function and derivative
    # bounds. Only geometry and metrics are consumed from this shared case.
    case = DiffusionCase(a, k, projected_modes(a, "constant"))
    engine = Integration if load == "constant" else ReciprocalIntegration
    integ = engine(case, net, coordinate, bits=bits, n=gauss_nodes)
    bootstrap = True
    hits = []
    terminal = None
    reason = "all_widths"
    while len(hits) < len(targets):
        # Radius is added on both sides of the dyadic panel sum. For every
        # skipped mesh its reported width is provably above the next target.
        if bootstrap or 2*integ.radius <= targets[len(hits)] or len(integ.queue) == max_cells:
            enclosure = integral_on_mesh(integ, float("inf") if bootstrap else deadline)
            bootstrap = False
            if enclosure is None:
                reason = "time_budget"
                break
            lower, upper = enclosure
            width = upper-lower
            terminal = {
                "lower": str(lower), "upper": str(upper), "width": str(width),
                "quadrature_radius": str(integ.radius), **counters(integ, start),
            }
            while len(hits) < len(targets) and width <= targets[len(hits)]:
                hits.append({"target": str(targets[len(hits)]), "hit": True, **terminal})
        if len(hits) == len(targets):
            break
        if perf_counter() >= deadline:
            reason = "time_budget"
            break
        if len(integ.queue) >= max_cells:
            reason = "cell_budget"
            break
        neg_radius, right, rect, split_x = heappop(integ.queue)
        integ.radius += neg_radius
        integ.measured.pop((right, rect), None)
        for child in children(rect, split_x):
            integ.insert(child, right)

    work = counters(integ, start)
    for target in targets[len(hits):]:
        hits.append({"target": str(target), "hit": False, **terminal})
    return {
        "method": "hermite", "weights_sha256": digest, "load": load,
        "coordinate": coordinate, "bits": bits, "gauss_nodes": gauss_nodes,
        "checkpoints": hits, "terminal": terminal, "work": work, "stop_reason": reason,
    }


def integrate(path, targets, max_cells, seconds):
    """Common benchmark API. Include unfinished work in a missed target's cost."""
    result = run(path, targets, max_cells, seconds)
    rows = []
    for checkpoint in result["checkpoints"]:
        reached = checkpoint["hit"]
        work = checkpoint if reached else result["work"]
        status = "reached" if reached else {
            "cell_budget": "leaf_budget", "time_budget": "time_budget",
        }[result["stop_reason"]]
        rows.append({
            "target": checkpoint["target"], "status": status,
            "lower": checkpoint["lower"], "upper": checkpoint["upper"],
            "width": checkpoint["width"], "elapsed_seconds": work["seconds"],
            "cells": work["cells"], "box_evals": work["box_evaluations"],
            "point_evals": work["point_evaluations"],
            "certificate_cells": checkpoint["cells"],
            "certificate_seconds": checkpoint["seconds"],
            "quadrature_panels": work["quadrature_panels"],
            "quadrature_radius": checkpoint["quadrature_radius"],
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weight", type=Path)
    parser.add_argument("--widths", nargs="+", required=True)
    parser.add_argument("--max-cells", type=int, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.weight, args.widths, args.max_cells, args.max_seconds), indent=2))
