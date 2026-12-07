"""Manufactured and narrow-layer checks, independent of the new holdout set."""

import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import islice
import json
from math import isqrt
from pathlib import Path

from phase5_certify import decision


HERE = Path(__file__).resolve().parent
DEST = HERE / "completion" / "stress"
TOL = F(3, 200)
ALPHA = F(2, 5)
KAPPA = F(3)


def polynomial_sum(*terms):
    result = {}
    for weight, poly in terms:
        for power, c in poly.items():
            result[power] = result.get(power, F(0)) + weight*c
    return {k:v for k,v in result.items() if v}


def multiply(p, q):
    result = {}
    for (i,j),c in p.items():
        for (l,m),d in q.items():
            key = i+l,j+m
            result[key] = result.get(key, F(0)) + c*d
    return {k:v for k,v in result.items() if v}


def derivative(p, axis):
    if axis == 0:
        return {(i-1,j):i*c for (i,j),c in p.items() if i}
    return {(i,j-1):j*c for (i,j),c in p.items() if j}


def value(p, x, y):
    return sum(c*x**i*y**j for (i,j),c in p.items())


def triangle_integral(p, lower):
    # Integrate over 0<y<x<1 or 0<x<y<1.
    return sum(c/((j+1 if lower else i+1)*(i+j+2)) for (i,j),c in p.items())


def line_moment_product(a, b):
    return sum(F(u*v, i+j+1) for i,u in enumerate(a) for j,v in enumerate(b))


def vertical_data(amplitude):
    resistance = ALPHA + (1-ALPHA)/KAPPA
    s_interface = ALPHA/resistance
    exact_energy = F(0)
    modes = [{"left": [], "right": [], "y": ["0","1","-1"]},
             {"left": [], "right": [], "y": ["1"]}]
    for side,xlen,a,s,d in (("left",ALPHA,F(1),F(0),s_interface),
                            ("right",1-ALPHA,KAPPA,s_interface,1-s_interface)):
        # Local coordinate t in [0,1], s(x)=s+d*t.
        b = (s*(1-s),d*(1-2*s),-d*d)
        bx = (b[1]/xlen,2*b[2]/xlen)
        f1 = 2*a*(d/xlen)**2
        modes[0][side] = [str(f1)]
        modes[1][side] = [str(2*a*c) for c in b]
        exact_energy += xlen*a*(line_moment_product(bx,bx)/30 + line_moment_product(b,b)/3)
    template = json.loads((HERE/"phase8"/"development"/"manufactured.json").read_bytes())
    template.update(interface=str(ALPHA),kappa=str(KAPPA),load=modes,
                    w3=["0"]*len(template["w3"]),b3=str(1+amplitude))
    flux = (1-2*s_interface)/(4*resistance)
    assert flux == -F(5,36)
    return template, exact_energy, flux


def fixture_inputs():
    _,energy,_ = vertical_data(0)
    precision = 10**4
    target = TOL**2/energy * precision**2
    below = F(isqrt(target.numerator//target.denominator),precision)
    assert below**2*energy < TOL**2 < (below+F(1,precision))**2*energy
    return {"exact":F(0), "small_1":F(1,8), "small_2":F(1,128),
            "small_3":F(1,8192), "small_4":F(1,262144),
            "threshold_below":below, "threshold_above":below+F(1,precision)}


def fixture_name(name):
    return DEST/"weights"/(name+".json")


def encoded(data):
    return (json.dumps(data,indent=2,default=str)+"\n").encode("utf-8")


def freeze_fixtures():
    (DEST/"weights").mkdir(parents=True,exist_ok=True)
    for name,t in fixture_inputs().items():
        content = encoded(vertical_data(t)[0])
        path = fixture_name(name)
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Manufactured weights changed for {name}")
        if not path.exists():
            path.write_bytes(content)


def oblique(kappa, amplitude, *, perfect=False):
    # The interface x=y splits the square into two fitted right triangles.
    b = {(1,1):F(1),(2,1):F(-1),(1,2):F(-1),(2,2):F(1)}
    g = multiply({(1,0):F(1),(0,1):F(-1)},b)
    grad = [derivative(g,j) for j in (0,1)]
    f = polynomial_sum(*[(-1,derivative(grad[j],j)) for j in (0,1)])
    psi = [derivative(b,1), polynomial_sum((-1,derivative(b,0)))]
    lam = F(1) if perfect else F(3,4)
    gamma = F(0) if perfect else kappa/(1+kappa)
    w = polynomial_sum((-lam*amplitude,b))
    q = [polynomial_sum((1,grad[j]),(gamma*amplitude,psi[j])) for j in (0,1)]
    divq = polynomial_sum((1,derivative(q[0],0)),(1,derivative(q[1],1)))
    if polynomial_sum((1,divq),(1,f)):
        raise ArithmeticError("Unbalanced oblique manufactured flux")
    high,raw,gap = F(0),F(0),F(0)
    for side,a in ((True,F(1)),(False,kappa)):
        v = polynomial_sum((1/a,g),(amplitude,b))
        # Compute the online lower and upper expressions independently of ||e||.
        raw += 2*triangle_integral(multiply(f,w),side)
        for j in (0,1):
            vj,wj = derivative(v,j),derivative(w,j)
            dv = polynomial_sum((1,q[j]),(-a,vj))
            dz = polynomial_sum((1,dv),(-a,wj))
            high += triangle_integral(multiply(dv,dv),side)/a
            gap += triangle_integral(multiply(dz,dz),side)/a
            raw -= a*triangle_integral(polynomial_sum((2,multiply(vj,wj)),(1,multiply(wj,wj))),side)
    status = decision(max(F(0),raw),high)
    # After decision use symmetry and one-dimensional bubble integrals.
    truth = amplitude**2*(1+kappa)/90
    expected_lower = (2*lam-lam**2)*truth
    expected_high = (1+gamma**2/kappa)*truth
    normal = value(grad[0],F(1,2),F(1,2))-value(grad[1],F(1,2),F(1,2))
    if (normal != F(1,8) or raw != expected_lower or high != expected_high or
            gap != high-raw or not raw <= truth <= high):
        raise ArithmeticError("Oblique balance, energy identity or independent truth check failed")
    return dict(kappa=kappa,amplitude=amplitude,witness="exact" if perfect else "perturbed",
                decision=status,lower_sq=raw,upper_sq=high,true_error_sq=truth,
                local_gap_sum=gap,interface_flux_dot_1_minus1=normal)


def oblique_suite():
    rows = [oblique(k,t) for k in (F(1,1000), F(1), F(1000))
            for t in (F(1,4),F(1,64),F(1,4096))]
    for t in (TOL-F(1,10**8),TOL,TOL+F(1,10**8),F(0)):
        for exact in (False,True):
            rows.append(oblique(F(89),t,perfect=exact))
    found = {(r["amplitude"],r["witness"]):r["decision"] for r in rows if r["kappa"]==89}
    assert found[TOL,"perturbed"] == "undecided" and found[TOL,"exact"] == "certified"
    assert found[TOL+F(1,10**8),"exact"] == "above_tolerance"
    return rows


def json_rows(rows):
    return json.loads(encoded(rows))


def vertical_suite():
    from completion_cert import certify_file, fair_enclosures
    from completion_fem import audit_field

    rows = []
    for name,t in fixture_inputs().items():
        path = fixture_name(name)
        cert = certify_file(path,exact=True,require_ratio=True,max_degree=4,
                            max_panels=96,max_steps=15)
        # Reference evidence enters only after the production decision.
        original, energy, flux = vertical_data(t)
        if path.read_bytes() != encoded(original):
            raise ArithmeticError(f"Different manufactured input: {name}")
        truth = t*t*energy
        assert cert["lower_sq"] <= truth <= cert["upper_sq"] and cert["oscillation"]==0
        if name=="exact":
            assert cert["lower_sq"]==0 and cert["decision"] in ("undecided","certified")
        elif truth <= TOL**2:
            assert cert["decision"] == "certified"
        else:
            assert cert["decision"] == "above_tolerance"
        if t and not cert["ratio_proven"]:
            raise ArithmeticError("Ratio certificate missing for positive manufactured error")
        audit = audit_field(ALPHA,KAPPA,cert["field"],load=original["load"])
        if (audit["primal_score"],audit["dual_energy"])!=(cert["C_lower"],cert["C_upper"]):
            raise ArithmeticError("Serialized manufactured witnesses do not reconstruct")
        keys = ("D","U","decision","ratio_proven","weights_sha256","lower_sq","upper_sq",
                "C_width","F_width","stop_reason","panels","nodes","field","local_gaps")
        rows.append(dict(case=name,amplitude=t,reference_error_sq=truth,
                         interface_flux=flux,**{key:cert[key] for key in keys}))

    fair = []
    for r in islice(fair_enclosures(fixture_name("small_2")),2):
        exact = rows[2]["reference_error_sq"]
        assert r["lower_sq"] <= exact <= r["upper_sq"]
        fair.append({key:r[key] for key in ("stage","D","U","lower_sq","upper_sq",
                                            "decision","degrees","bits","panels","ratio_proven")})
    assert not fair[0]["ratio_proven"] and fair[-1]["ratio_proven"]

    narrow_file = HERE/"phase6_weights_spike.json"
    r = certify_file(narrow_file,max_degree=8,require_ratio=True,max_steps=15)
    with (HERE/"phase6_results.csv").open(encoding="utf-8",newline="") as f:
        ref = next(row for row in csv.DictReader(f) if row["case"]=="spike")
    with (HERE/"phase6_fixed.csv").open(encoding="utf-8",newline="") as f:
        blind = next(row for row in csv.DictReader(f) if row["case"]=="spike" and row["order"]=="16")
    assert r["decision"]=="above_tolerance" and blind["apparent_decision"]=="certified"
    assert r["lower_sq"] <= F(ref["lower_sq"]) <= F(ref["upper_sq"]) <= r["upper_sq"]
    narrow = {k:r[k] for k in ("D","U","decision","weights_sha256","lower_sq","upper_sq",
                               "F_width","C_width","panels","nodes","field")}
    assert narrow["weights_sha256"] == sha256(narrow_file.read_bytes()).hexdigest()
    narrow.update(control_fixed_16_decision=blind["apparent_decision"],
                  earlier_D=ref["D"],earlier_U=ref["U"])
    return dict(vertical=rows,fair_levels=fair,narrow_layer=narrow)


def check_results(*,record=False):
    data = dict(**vertical_suite(),oblique=oblique_suite())
    path = DEST/"results.json"
    if record:
        path.write_bytes(encoded(data))
    else:
        if json_rows(data)!=json.loads(path.read_bytes()):
            raise ValueError("Stress certificates differ from archived evidence")
    print("Verified 7 production manufactured inputs, 2 exact continuation stages, "
          "1 frozen narrow-layer certificate and 17 oblique exact checks.")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures",action="store_true",help="create deterministic development inputs")
    ap.add_argument("--oblique",action="store_true",help="print exact diagonal-interface results")
    ap.add_argument("--record",action="store_true",help="archive the development stress certificates")
    args = ap.parse_args()
    if args.fixtures:
        freeze_fixtures()
    elif args.oblique:
        print(json.dumps(oblique_suite(),default=str,indent=2))
    else:
        check_results(record=args.record)


if __name__ == "__main__":
    main()
