"""Certify a fixed conforming candidate, using only the current problem data."""

from fractions import Fraction as F
from time import perf_counter

import phase4_core
import phase4_residual as residual
from select_modes_2d import certify as original_global


_mirror = phase4_core.prepare(6)
LOCAL_GAP_RATIO_SQ = F(41, 40)


def clear_caches():
    global _mirror
    _mirror = phase4_core.prepare(6)
    residual.clear_caches()


def decision(upper, lower, tol):
    if lower > tol*tol:
        return "above_tolerance"
    if upper <= tol*tol and upper <= 4*lower:
        return "certified"
    return "undecided"


def certify_prediction(problem, trial, tol=F(3, 200)):
    tol = F(tol)
    if tol <= 0:
        raise ValueError("A positive tolerance is required")
    start = perf_counter()
    cells, jump, value = residual.split_fields(problem, trial)
    fields, upper = residual.local_lift(cells, jump)
    lifted = perf_counter()
    test = residual.witness(cells, jump)
    lower = test["squared"]
    witnessed = perf_counter()
    target = min(4*lower, tol*tol)
    global_count = 0
    if decision(upper, lower, tol) == "undecided":
        upper, global_count = residual.relax_flux(cells, fields, upper, target, max_modes=2)
    screened = perf_counter()
    data = dict(primal_value=value, lifted_sec=lifted-start, witness_sec=witnessed-lifted,
                screen_sec=screened-witnessed, local_sec=0., mirror_sec=0., fallback_sec=0.,
                witness_tests=test["count"], global_modes=global_count, local_modes=0,
                screened_upper_sq=upper, screened_lower_sq=lower, target_sq=target,
                new_block_dofs=0, active_blocks="")
    route = "residual"
    if decision(upper, lower, tol) == "undecided" and upper <= LOCAL_GAP_RATIO_SQ*target:
        local_start = perf_counter()
        upper, count = residual.relax_flux(cells, fields, upper, target, max_modes=1, strip=True)
        data.update(local_modes=count, local_sec=perf_counter()-local_start)
        route += "+strip"
    if decision(upper, lower, tol) == "undecided":
        mirror_start = perf_counter()
        model = phase4_core.bounds(problem, trial, _mirror, primal_value=value)
        data["mirror_sec"] = perf_counter()-mirror_start
        if model["status"] == "bounded":
            upper = min(upper, model["upper_sq"])
            lower = max(lower, model["lower_sq"])
            data.update(new_block_dofs=model["new_primal_dofs"]+model["new_flux_dofs"],
                        active_blocks=" ".join(model["active_blocks"]))
            route += "+mirror"
    if decision(upper, lower, tol) == "undecided":
        fallback_start = perf_counter()
        backup = original_global(problem, trial, tol, factor=2, witness_degree=7)
        upper = min(upper, backup.upper_sq)
        lower = max(lower, backup.lower_sq)
        data["fallback_sec"] = perf_counter()-fallback_start
        route += "+global"
    if not 0 <= lower <= upper:
        raise ArithmeticError("Inconsistent bounds for the fixed prediction")
    return dict(status=decision(upper,lower,tol), route=route, upper_sq=upper, lower_sq=lower, **data)


if __name__ == "__main__":
    import argparse
    from math import sqrt
    from select_modes_2d import read_candidate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="existing two-patch candidate JSON")
    parser.add_argument("--tolerance", type=F, default=F(3, 200))
    args = parser.parse_args()
    problem, trial, _ = read_candidate(args.input)
    result = certify_prediction(problem, trial, args.tolerance)
    print(f"status={result['status']} route={result['route']} tolerance={args.tolerance}")
    print(f"lower_sq={result['lower_sq']}\nupper_sq={result['upper_sq']}")
    print(f"energy error (rounded): [{sqrt(result['lower_sq']):.9g}, {sqrt(result['upper_sq']):.9g}]")
