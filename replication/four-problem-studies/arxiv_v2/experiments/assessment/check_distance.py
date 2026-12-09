"""Independent polynomial identities and two trained physical-load overlap checks."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

from distance import (BITS, DiffusionCase, DistanceIntegral, F, PatchGradient,
                      Reference, activate, mapped)
from completion_cert import decode


HERE = Path(__file__).resolve().parent


def integral_square(polynomial):
    return sum(c*d/(i+j+1) for i,c in enumerate(polynomial) for j,d in enumerate(polynomial))


def bubble_power(start, length):
    return (start*(1-start), length*(1-2*start), -length**2)


def manufactured(a, k, multiplier, coordinate):
    case = DiffusionCase(a, k, ())
    # This conforming Q2 finite element field is exactly B(x)B(y).
    field = dict(degrees=[2,2], temperature=[-a*(1-a), a*a, (1-a)**2])
    net = dict(architecture="dense_tanh2", W1=[[1,1]], b1=[0],
               W2=[[1]], b2=[0], w3=[0], b3=multiplier)
    split = a if coordinate == "physical" else mapped(case,a)
    patches = [PatchGradient(field, side, r) for side,r in
               enumerate(((F(0),split),(split,F(1))))]
    expected = F(0)
    for right, patch in enumerate(patches):
        material = k if right else F(1)
        x0, length = (a,1-a) if right else (F(0),a)
        difference = [multiplier*v-w for v,w in
                      zip(bubble_power(patch.lo,patch.span), bubble_power(x0,length))]
        derivative = [i*v for i,v in enumerate(difference) if i]
        expected += material/length*integral_square(derivative)/30
        expected += material*length*integral_square(difference)/3
    integration = DistanceIntegral(case,net,coordinate,patches)
    low, high = integration.tighten(F(1,10**10),64)
    if not low <= expected <= high:
        raise ArithmeticError((expected,low,high))
    # The 16-node tensor rule is exact in exact arithmetic on this polynomial
    # density. This also detects accidentally using a derivative as a weight.
    fixed_reference = SimpleNamespace(case=case, patches=lambda _: patches)
    numerical = Reference.gauss16(fixed_reference, net, coordinate, F(3,200))
    if not isclose(numerical["approx_distance"]**2, float(expected), rel_tol=1e-12, abs_tol=1e-26):
        raise ArithmeticError(("Incorrect Gauss16 distance", expected, numerical))
    return dict(coordinate=coordinate,multiplier=str(multiplier),distance_squared=str(expected),
                enclosed_by=[str(max(F(0),low)),str(high)],panels=len(integration.queue))


def trained():
    flat = activate()
    evidence = flat / "completion/evidence"
    with (evidence / "case_costs.csv").open(newline="",encoding="utf8") as f:
        old = {row["case"]+"_"+row["coordinate"]:row for row in csv.DictReader(f) if row["engine"]=="new"}
    rows = []
    for name in ("a0_k1_constant_resistance","a1_k2_reciprocal_physical"):
        a,k,load,net,coord,digest = decode(evidence/"weights"/(name+".json"))
        tol=F(3,200)
        ref=Reference(a,k,load,tol)
        fresh=ref.assess(net,coord,F(1,1000),64,tol)
        original=old[name]
        lower=max(fresh["lower_sq"],F(original["lower_sq"]))
        upper=min(fresh["upper_sq"],F(original["upper_sq"]))
        if lower>upper:
            raise ArithmeticError(f"Disjoint independently computed E enclosures for {name}")
        approx=ref.gauss16(net,coord,tol)["approx_distance"]
        rows.append(dict(name=name,weight_sha256=digest,reference_eta=str(ref.eta),
                         distance_squared_interval=[str(fresh["distance_lower_sq"]), str(fresh["distance_upper_sq"])],
                         common_squared_error_interval=[str(lower),str(upper)],
                         decision=fresh["decision"], panels=fresh["panels"],nodes=fresh["nodes"],
                         Gauss16_distance=approx))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    analytic=[manufactured(F(1,3),F(8),m,c) for c in ("physical","resistance") for m in (1,2)]
    result=dict(bits=BITS,manufactured=analytic,trained=trained())
    target=HERE/"distance_checks.json"
    if args.write:
        target.write_bytes((json.dumps(result,indent=2)+"\n").encode("utf8"))
    else:
        previous=json.loads(target.read_bytes())
        for a,b in zip(previous["trained"],result["trained"],strict=True):
            if not isclose(a.pop("Gauss16_distance"),b.pop("Gauss16_distance"),rel_tol=1e-10):
                raise RuntimeError("Floating Gauss check changed")
        if previous!=result:
            raise RuntimeError("Exact distance check changed")
    print("Four exact manufactured distances enclosed; two trained R3 error intervals overlap the archived certificates.")


if __name__=="__main__":
    main()
