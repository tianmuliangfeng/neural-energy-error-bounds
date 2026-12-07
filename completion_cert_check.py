"""Development-only tests against pre-existing networks and independent strict bounds."""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from completion_cert import certify_file, decode
from completion_fem import audit_field
from completion_load import projected_modes
from completion_quadrature import Integration, hermite_rule
from modal_core import affine, derivative, moment, multiply
from phase5_data import DiffusionCase
from phase5_integral import Dyadic
from phase6_integral import NodeModel
from phase8_cert import mapped

HERE=Path(__file__).resolve().parent
OLD=HERE/"phase8"/"evidence"
OUT=HERE/"completion"/"development"/"certificate_checks.json"


def read(name):
    with (OLD/name).open(encoding="utf-8",newline="") as s:
        return list(csv.DictReader(s))


def overlaps(lo,hi,other_lo,other_hi):
    if max(lo,F(other_lo))>min(hi,F(other_hi)):
        raise AssertionError("Disjoint independently obtained enclosures")


def polynomial_functional(case,coordinate,value):
    # Exact physical derivative and polynomial moments on each material.
    bubble=(F(0),F(1),F(-1))
    by2=moment(bubble,bubble)
    dy2=moment(derivative(bubble),derivative(bubble))
    total=F(0)
    for side,(left,right,a) in enumerate(((F(0),case.interface,F(1)),(case.interface,F(1),case.kappa))):
        lo,hi=((mapped(case,left),mapped(case,right)) if coordinate=="resistance" else (left,right))
        bx=affine(bubble,lo,hi-lo)
        bx_t=derivative(bx)
        w=right-left
        total+=a*value**2*(moment(bx_t,bx_t)*by2/w+moment(bx,bx)*dy2*w)
        total-=2*w*value*sum(moment(m.right if side else m.left,bx)*moment(m.y,bubble) for m in case.loads)
    return total


def integral_checks():
    data=json.loads((OLD/"weights"/"center_20_resistance_legacy.json").read_bytes())
    a,k=F(data["interface"]),F(data["kappa"])
    actual=NodeModel(data,Dyadic(110))
    sample=Integration(DiffusionCase(a,k,projected_modes(a,"constant")),data,"resistance")
    points=[(F(i,17),F((7*i+1)%17,17)) for i in range(17)]
    for x,y in points:
        center=sample.model.field(x,y)
        high=actual.field(x,y)
        for c,e,(l,h) in zip(center,sample.model.errors,high):
            if not F(c-e,sample.unit)<=F(l,1<<110)<=F(h,1<<110)<=F(c+e,sample.unit):
                raise AssertionError("High-precision value or gradient outside the centre-error envelope")
    constant=dict(data,b3="7/9",w3=["0"]*len(data["w3"]))
    polynomials=[]
    for load in ("constant","reciprocal"):
        case=DiffusionCase(a,k,projected_modes(a,load,6))
        for coordinate in ("physical","resistance"):
            integ=Integration(case,constant,coordinate)
            fl,fu=integ.tighten(F(1,10**8),512)
            exact=polynomial_functional(case,coordinate,F(7,9))
            if not fl<=exact<=fu:
                raise AssertionError("Exact polynomial integral missed")
            polynomials.append(dict(load=load,coordinate=coordinate,exact=str(exact),lower=str(fl),upper=str(fu)))
    return dict(gradient_components_checked=3*len(points),polynomials=polynomials)


def development():
    independent={(r["case"],r["coordinate"],r["training"]):r
                 for r in read("global_audit.csv") if not r["field"]}
    regions=read("regional_audit.csv")
    evidence=[]
    for old in read("requests.csv"):
        if old["route"]!="frozen":
            continue
        key=tuple(old[q] for q in ("case","coordinate","training"))
        path=OLD/old["weight_file"]
        r=certify_file(path)
        if r["weights_sha256"]!=old["weights_sha256"] or (r["decision"]!="undecided" and
            old["decision"]!="undecided" and r["decision"]!=old["decision"]):
            raise AssertionError(f"Decision or frozen file changed: {path.name}")
        overlaps(r["F_lower"],r["F_upper"],old["F_lower"],old["F_upper"])
        ref=independent[key]
        overlaps(r["lower_sq"],r["upper_sq"],ref["lower_sq"],ref["upper_sq"])
        if not r["C_lower"]<=F(ref["C_ref_lower"])<F(ref["C_ref_upper"])<=r["C_upper"]:
            raise ArithmeticError("Independent compliance outside witness envelope")
        local=[row for row in regions if tuple(row[q] for q in ("case","coordinate","training"))==key]
        if len(local)!=3:
            raise ValueError("Missing historical regional check")
        overlaps(r["lower_sq"],r["upper_sq"],sum(F(s["lower_sq"]) for s in local),
                 sum(F(s["upper_sq"]) for s in local))
        field=audit_field(r["interface"],r["kappa"],r["field"])
        if (field["primal_score"],field["dual_energy"],field["local_gaps"])!=(
            r["C_lower"],r["C_upper"],r["local_gaps"]):
            raise ArithmeticError("Inconsistent witness re-integration")
        evidence.append(dict(case=path.stem,checks=["existing_F","independent_C","independent_global",
                             "three_regions","witness_reintegration"],
                             **{s:str(r[s]) for s in ("decision","F_lower","F_upper","C_lower","C_upper",
                                "lower_sq","upper_sq","nodes","weights_sha256")}))
        print(f"{path.stem} {r['decision']}, {r['nodes']} nodes, {r['seconds']:.3f}s",flush=True)
    if len(evidence)!=24:
        raise ValueError("All 24 historical networks are required")
    data=integral_checks()
    with TemporaryDirectory() as tmp:
        # Reciprocal forcing on a *historical geometry*, separate from holdout.
        name="center_20_resistance_legacy.json"
        payload=json.loads((OLD/"weights"/name).read_bytes())
        payload["load"]="reciprocal"
        path=Path(tmp)/name
        path.write_text(json.dumps(payload),encoding="utf-8")
        r=certify_file(path)
        old=certify_file(path,engine="legacy",max_panels=8192)
        overlaps(r["F_lower"],r["F_upper"],old["F_lower"],old["F_upper"])
        overlaps(r["lower_sq"],r["upper_sq"],old["lower_sq"],old["upper_sq"])
        data["reciprocal_dev"]={s:str(r[s]) for s in ("decision","lower_sq","upper_sq","oscillation",
                                                       "F_lower","F_upper","nodes","load_degree")}
        print("Reciprocal development case and projected-source gap verified.",flush=True)
    data["historical"]=evidence
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args=parser.parse_args()
    result=development()
    if args.record:
        OUT.parent.mkdir(parents=True,exist_ok=True)
        with OUT.open("x",encoding="utf-8",newline="\n") as s:
            s.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
    elif result!=json.loads(OUT.read_bytes()):
        raise ValueError("Different development receipt")
    print("Verified historical 24 frozen fields, 72 regions, two data models, and node error arithmetic.")
