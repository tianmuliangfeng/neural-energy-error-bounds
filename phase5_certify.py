"""Certify one frozen temperature field. All endpoints and decisions are rational."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

from phase5_data import case_from_data, network_from_data, ratio, validate_network
from phase5_integral import clear_caches as clear_integration_cache
from phase5_pde import clear_caches, compliance_bounds


def root_text(value, *, upward, digits=12):
    """Outward decimal enclosure of sqrt(value) by integer arithmetic."""
    scale = 10**digits
    n = value.numerator * scale**2
    i = isqrt(n // value.denominator)
    if upward and i*i*value.denominator < n:
        i += 1
    return f"{i//scale}.{i%scale:0{digits}d}"


def decision(lower_sq, upper_sq, tolerance=F(3,200)):
    if not 0 <= lower_sq <= upper_sq or tolerance <= 0:
        raise ValueError("Invalid enclosure or tolerance")
    if upper_sq <= tolerance**2 and upper_sq <= 4*lower_sq:
        return "certified"
    if lower_sq > tolerance**2:
        return "above_tolerance"
    return "undecided"


def certify(case, network, *, degree=6, f_width=F(1,10**8), max_panels=1024,
            order=None, bits=80, tolerance=F(3,200), strategy="adaptive"):
    start = perf_counter()
    validate_network(network)
    tolerance, f_width = ratio(tolerance), ratio(f_width)
    if tolerance <= 0 or f_width <= 0:
        raise ValueError("Positive error and integration tolerances are required")
    deep = network["architecture"] == "dense_tanh2"
    if deep:
        from phase6_integral import energy_interval
    elif network["architecture"] == "dense_tanh":
        from phase5_dense_integral import energy_interval
    else:
        from phase5_integral import energy_interval
    config = dict(abs_tol=f_width, max_panels=max_panels, bits=bits)
    if deep:
        config["strategy"] = strategy
    elif strategy != "adaptive":
        raise ValueError("Uniform refinement is available for dense_tanh2")
    if order is not None:
        config["order"] = order
    begin_f = perf_counter()
    net = energy_interval(case,network,**config)
    end_f = perf_counter()
    pde = compliance_bounds(case.interface,case.kappa,case.loads,degree)
    end_c = perf_counter()
    fl, fu, cl, cu = net["lower"],net["upper"],pde["lower"],pde["upper"]
    raw, high = fl+cl, fu+cu
    if fl > fu or cl > cu or high < 0:
        raise ArithmeticError("Inconsistent rigorous endpoints")
    low = max(F(0),raw)
    record = dict(decision=decision(low,high,tolerance),D=root_text(low,upward=False),
                  U=root_text(high,upward=True),raw_lower_sq=raw,lower_sq=low,upper_sq=high,
                  F_lower=fl,F_upper=fu,F_width=fu-fl,C_lower=cl,C_upper=cu,C_width=cu-cl,
                  tolerance=tolerance,degree=degree,f_target=f_width,f_target_met=net["converged"],
                  max_panels=max_panels,bits=bits,architecture=network["architecture"],
                  route=pde["route"],primal_dofs=pde["primal_dofs"],flux_dofs=pde["flux_dofs"],
                  panels=net["panels"],order=order if order is not None else net.get("order",12),
                  panel_type="rectangles" if deep or network["architecture"]=="dense_tanh" else "1d_intervals",
                  f_seconds=end_f-begin_f,c_seconds=end_c-end_f)
    for key in ("x_panels","y_panels","nodes","tanh_points"):
        if key in net:
            record[key] = net[key]
    if deep:
        record["strategy"] = strategy
        record.update({k:v for k,v in net.items() if k not in {
            "lower","upper","width","converged"} and k not in record})
    record["seconds"] = perf_counter()-start
    return record


def certify_file(weights, case_file=None, **options):
    """Time file input, fresh PDE geometry, both enclosures and the decision."""
    start = perf_counter()
    clear_caches()
    clear_integration_cache()
    weight_bytes = Path(weights).read_bytes()
    payload = json.loads(weight_bytes)
    network = network_from_data(payload)
    case_bytes = Path(case_file).read_bytes() if case_file else weight_bytes
    case = case_from_data(json.loads(case_bytes) if case_file else payload)
    result = certify(case,network,**options)
    result["weights_sha256"] = hashlib.sha256(weight_bytes).hexdigest()
    result["case_sha256"] = hashlib.sha256(case_bytes).hexdigest()
    result["interface"],result["kappa"] = case.interface, case.kappa
    result["seconds"] = perf_counter()-start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("--case",type=Path,help="Separate exact PDE data if absent from weights")
    parser.add_argument("--degree",type=int,default=6)
    parser.add_argument("--f-width",type=F,default=F(1,10**8))
    parser.add_argument("--max-panels",type=int,default=1024)
    parser.add_argument("--order",type=int,default=None)
    parser.add_argument("--bits",type=int,default=80)
    parser.add_argument("--tolerance",type=F,default=F(3,200))
    parser.add_argument("--strategy",choices=("adaptive","uniform"),default="adaptive")
    args = vars(parser.parse_args())
    args["case_file"] = args.pop("case")
    print(json.dumps(certify_file(**args),default=str,indent=2))


if __name__ == "__main__":
    main()
