"""Certified selection of tangential flux modes on the two-patch square.

Input data are exact coefficients, with no reference solution or interface trace.
Run 'python -B select_modes_2d.py candidate_2d.json' to check a supplied field.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import json
from math import sqrt
from pathlib import Path

from interface_moments_2d import diagnose
from modal_core import Mode, Problem, Projection, primitive, scale, stream_mode, trial_basis


def load_family(name):
    if name == "constant":
        return (Mode((1,), (1,), (1,)),)
    if name == "linear_y":
        return (Mode((1,), (1,), (0, 2)),)
    if name == "split_y":
        return (Mode((1,), (0,), (1,)), Mode((0,), (1,), (0, 2)))
    raise ValueError(f"Unknown benchmark load: {name}")


def smooth_space(p):
    # Global modes and the powers >=2 of the truncated x coordinate all
    # have a continuous first x derivative at the material interface.
    for j in range(p + 1):
        for i in range(p + 1):
            if i or j:
                yield stream_mode("global", i, j)
        for i in range(2, p + 1):
            yield stream_mode("hinge", i, j)


@dataclass
class Result:
    status: str
    lower_sq: F
    upper_sq: F
    primal_value: F
    trace: list
    degrees: tuple
    bulk_dofs: int
    score_calls: int
    witness_dofs: int
    load_lift_dofs: int
    correction: dict


def certify(problem, trial, tolerance, *, min_degree=3, max_degree=6, policy="greedy",
            factor=None, witness_degree=6, use_load_lift=True, before_mode=None, patch_stop=None,
            defer_witness_to=None):
    """Return a bound for a fixed conforming prediction or an explicit undecided status.

    'greedy' ranks by exact one-mode gain. 'ascending' is a fixed-order control,
    including its zero-gain steps. 'smooth_only' disables all interface modes.
    Optional factor adds a certified effectivity requirement to passing.
    An optional patch_stop supplies certified squared bounds for the same field
    before the first global degree increase. Its correction may live on a finer
    partition. In this mode Result.correction is the background stream; the
    patch bound and the background certificate are recorded separately.
    defer_witness_to postpones the rich global primal test until the specified
    global flux degree has been exhausted, retaining the local lower bound.
    """
    tolerance = F(tolerance)
    factor = F(factor) if factor is not None else None
    if tolerance <= 0 or max_degree < min_degree or min_degree < 1 or witness_degree < 2:
        raise ValueError("Use a positive tolerance and valid polynomial degrees")
    if factor is not None and factor < 1:
        raise ValueError("The effectivity factor must be at least one")
    if policy not in ("greedy", "ascending", "smooth_only"):
        raise ValueError("Unknown selection policy")
    if defer_witness_to is not None and (patch_stop is None or not min_degree <= defer_witness_to <= max_degree):
        raise ValueError("A deferred witness requires a patch and a stage within the degree range")
    value = problem.primal_value(trial)  # checks interface and boundary traces
    raw = value + problem.tau_sq()
    dual = Projection(lambda a, b: problem.inner(a, b, dual=True), problem.dual_rhs)

    def residual(w):
        return problem.load(w) - sum(c * problem.inner(z, w) for z, c in trial.items() if c)

    witness = Projection(problem.inner, residual)
    history, selected = [], []
    calls = 0
    load_dofs = 0
    bulk = set()
    local_upper, local_lower = raw, F(0)
    attempted_patch = False

    def record(p, action, gain=0, scores=()):
        upper = min(raw - dual.captured, local_upper)
        lower = max(witness.captured, local_lower)
        assert 0 <= lower <= upper
        history.append(dict(stage=p, action=action, gain_sq=F(gain), upper_sq=upper,
                            lower_sq=lower, scores=list(scores)))
        if patch_stop is not None:
            history[-1].update(background_upper_sq=raw - dual.captured,
                               global_witness_sq=witness.captured)
        if lower > tolerance**2:
            return "above_tolerance"
        if upper <= tolerance**2 and (factor is None or upper <= factor**2 * lower):
            return "certified"
        return None

    def add_witness(p):
        for w in trial_basis(witness_degree):
            witness.add(w)
        return record(p, "witness")

    def try_patch(p):
        # Do not reevaluate a frozen background across local solver calls.
        # This upper_sq is always the one from the very correction passed in.
        nonlocal local_upper, local_lower, attempted_patch
        attempted_patch = True
        base = raw - dual.captured
        bounds = patch_stop(problem, trial, dual.coefficients(), base)
        local_upper, local_lower = bounds["upper_sq"], bounds["lower_sq"]
        if not 0 <= local_lower <= local_upper <= base:
            raise ValueError("Inconsistent local energy enclosure")
        status = record(p, "patch_energy")
        history[-1].update(patch_upper_sq=local_upper, patch_lower_sq=local_lower)
        history[-1]["patch_evidence"] = bounds
        if status is None and factor is not None and defer_witness_to is None:
            status = add_witness(p)
        return status

    def finish(status):
        row = history[-1]
        correction = {b: z for b, z in dual.coefficients().items() if z}
        row["final_diagnostics"] = diagnose(problem, trial, correction, row["upper_sq"],
                                             range(max(1, row["stage"]) + 1))
        return Result(status, row["lower_sq"], row["upper_sq"], value, history,
                      tuple(selected), len(bulk), calls, len(witness.modes), load_dofs, correction)

    for w in trial_basis(2):
        witness.add(w)
    status = record(0, "raw")
    if status:
        return finish(status)

    # A requested relative tightness asks a different question and needs a
    # sufficiently rich independent primal witness even for a good prediction.
    if factor is not None and patch_stop is None:
        status = add_witness(0)
        if status:
            return finish(status)

    for p in range(min_degree, max_degree + 1):
        if patch_stop is not None and p > min_degree and not attempted_patch:
            status = try_patch(p - 1)
            if status:
                return finish(status)
        if factor is not None and defer_witness_to is not None and p == defer_witness_to + 1:
            status = add_witness(p - 1)
            if status:
                return finish(status)
        for b in smooth_space(p):
            if b not in bulk:
                dual.add(b)
                bulk.add(b)
        status = record(p, "smooth")
        if status:
            return finish(status)
        if policy == "smooth_only":
            continue
        available = [j for j in range(p + 1) if j not in selected]
        while available:
            if policy == "greedy":
                scores = [(j, dual.gain(stream_mode("hinge", 1, j))) for j in available]
                calls += len(scores)
                j, gain = max(scores, key=lambda pair: pair[1])
                if not gain:
                    record(p, "dictionary_stationary", scores=scores)
                    break
            else:
                j = available[0]
                gain = dual.gain(stream_mode("hinge", 1, j))
                calls += 1
                scores = [(j, gain)]
            previous = dual.captured
            current = dual.coefficients()
            before = diagnose(problem, trial, current, raw - previous, [j])[0]
            if before_mode is not None:
                before_mode(problem, trial, current, raw - previous, stage=p, j=j, old=before)
            dual.add(stream_mode("hinge", 1, j))
            assert dual.captured == previous + gain
            selected.append(j)
            available.remove(j)
            status = record(p, f"add_L{j}", gain, scores)
            history[-1]["before_diagnostic"] = before
            if status:
                return finish(status)

    # A high-frequency source can be orthogonal to every tested mode. Rotating
    # a double primitive replaces the horizontal lift by a vertical lift. Each
    # separable load term supplies one such admissible, data-dependent direction.
    if patch_stop is not None and not attempted_patch:
        status = try_patch(max_degree)
        if status:
            return finish(status)
    if factor is not None and defer_witness_to == max_degree:
        status = add_witness(max_degree)
        if status:
            return finish(status)
    if use_load_lift:
        for t in problem.tau:
            b = Mode(scale(t.left, -1), scale(t.right, -1), primitive(t.y))
            improvement = dual.gain(b)
            calls += 1
            if improvement:
                dual.add(b)
                load_dofs += 1
                status = record(max_degree, "load_lift", improvement)
                if status:
                    return finish(status)
    if factor is None:
        for w in trial_basis(witness_degree):
            witness.add(w)
    status = record(max_degree, "final_witness")
    if status is None:
        status = "tolerance_only" if history[-1]["upper_sq"] <= tolerance**2 else "undecided"
    return finish(status)


def read_candidate(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream, parse_float=F)
    def mode(term):
        return Mode(term["left"], term["right"], term["y"])
    problem = Problem(F(data["kappa"]), [mode(t) for t in data["load"]])
    trial = {}
    for term in data["prediction"]:
        b = mode(term)
        trial[b] = trial.get(b, F(0)) + F(term.get("coefficient", 1))
    return problem, trial, F(data["tolerance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--tolerance", type=F)
    parser.add_argument("--min-degree", type=int, default=3)
    parser.add_argument("--max-degree", type=int, default=6)
    parser.add_argument("--witness-degree", type=int, default=6)
    parser.add_argument("--factor", type=F)
    parser.add_argument("--no-load-lift", action="store_true")
    parser.add_argument("--details", action="store_true", help="print all decisions and moment intervals")
    args = parser.parse_args()
    problem, trial, default_tolerance = read_candidate(args.input)
    tol = args.tolerance if args.tolerance is not None else default_tolerance
    result = certify(problem, trial, tol, min_degree=args.min_degree, max_degree=args.max_degree,
                     factor=args.factor, witness_degree=args.witness_degree, use_load_lift=not args.no_load_lift)
    assert result.upper_sq == problem.certificate_sq(trial, result.correction)
    print(f"status={result.status}; tolerance={tol}; selected Legendre degrees={result.degrees}")
    print(f"lower_sq={result.lower_sq}\nupper_sq={result.upper_sq}")
    print(f"energy-error interval (rounded for display): "
          f"[{sqrt(float(result.lower_sq)):.9g}, {sqrt(float(result.upper_sq)):.9g}]")
    for row in result.trace:
        if args.details:
            print(f"p={row['stage']} {row['action']}: D={sqrt(float(row['lower_sq'])):.9g}, "
                  f"U={sqrt(float(row['upper_sq'])):.9g}")
        if "before_diagnostic" in row:
            moment = row["before_diagnostic"]
            print(f"before {row['action']}: squared gain={row['gain_sq']}, "
                  f"true moment mismatch proved={moment['certain_missing']}")
            if args.details:
                center, radius = float(moment["true_jump_center"]), sqrt(float(moment["radius_sq"]))
                print(f"  J interval (rounded): [{center-radius:.9g}, {center+radius:.9g}], "
                      f"current flux moment={moment['current_jump']}")
