"""Certificate for the sum of a saved conforming field and a neural correction."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

from completion_cert import decode
from completion_fem import audit_field, solve_fem
from completion_load import sqrt_upper
from completion_quadrature import Integration
from phase5_certify import decision, root_text
from phase5_data import DiffusionCase
from phase8_cert import strip_integral


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE/"completion"/"stress"/"enriched"
TOL = F(3,200)


def squared_sum_bounds(glo,ghi,z_upper_sq,bits):
    if not 0<=glo<=ghi or not 0<=z_upper_sq:
        raise ValueError("Invalid correction or background squared norm")
    den=1<<bits
    lower_g=F(isqrt((glo.numerator<<(2*bits))//glo.denominator),den)
    upper_z=sqrt_upper(z_upper_sq,bits)
    return max(F(0),lower_g-upper_z)**2, (sqrt_upper(ghi,bits)+upper_z)**2


def certify_enriched(field_path, weights_path, *, load=None, tolerance=TOL,
                     network_width=F(1,10**7),bits=80,max_panels=1024):
    """Validate both inputs and enclose ||u-(z+g)|| by the triangle inequality.

    The caller can supply the PDE load explicitly. By default use the frozen
    network file's load field. The checked field and network must have the same
    physical material geometry. Joint training is not required.
    """
    if network_width<=0 or max_panels<2 or bits<32:
        raise ValueError("Require positive tolerance, two panels and at least 32 bits")
    raw=Path(field_path).read_bytes()
    field=json.loads(raw)
    a,k,data_load,net,coord,weights_id=decode(weights_path)
    load=data_load if load is None else load
    background=audit_field(a,k,field,load=load)
    zero=DiffusionCase(a,k,())
    integration=Integration(zero,net,coord,bits=bits,n=6)
    lo,hi=integration.tighten(F(network_width),max_panels)
    lo=max(F(0),lo)
    low,high=squared_sum_bounds(lo,hi,background["upper_sq"],bits)
    tol=F(tolerance)
    return dict(decision=decision(low,high,tol),D=root_text(low,upward=False),
                U=root_text(high,upward=True),lower_sq=low,upper_sq=high,
                correction_sq_lower=lo,correction_sq_upper=hi,
                background_upper_sq=background["upper_sq"],data_oscillation=background["oscillation"],
                background_degrees=background["degrees"],panels=len(integration.queue),
                nodes=integration.nodes,weights_sha256=weights_id,
                field_sha256=sha256(raw).hexdigest(),tolerance=tol)


def write_json(data):
    return (json.dumps(data,default=str,indent=2)+"\n").encode("utf-8")


def check(*, record=False):
    original=HERE/"phase6_weights_centered.json"
    source=original.read_bytes()
    field_path=ARCHIVE/"field.json"
    if record:
        ARCHIVE.mkdir(parents=True,exist_ok=True)
        # Only direct FEM and the declared energy tolerance choose the background.
        backed=solve_fem(F(1,2),2,F(1,500)**2)
        assert backed["decision"]=="certified"
        field_path.write_bytes(write_json(backed["field"]))
    records=[]
    for scale,label in ((F(1,16),"certified"),(F(1,4),"above_tolerance")):
        network=json.loads(source)
        network["w3"]=[str(F(c)*scale) for c in network["w3"]]
        network["b3"]=str(F(network["b3"])*scale)
        path=ARCHIVE/("weights_"+str(scale.denominator)+".json")
        if record:
            path.write_bytes(write_json(network))
        if path.read_bytes()!=write_json(network):
            raise ArithmeticError("The trained correction was changed")
        r=certify_enriched(field_path,path)
        if r["decision"]!=label:
            raise ArithmeticError(f"Expected {label} for enriched case")
        # Post-decision alternative nodal algebra, cubature and remainder.
        a,k,_,net,coord,_=decode(path)
        zero=DiffusionCase(a,k,())
        independent=strip_integral(zero,net,coord,0,1,f_width=F(1,10**8))
        if (independent["lower"]>r["correction_sq_upper"] or
                independent["upper"]<r["correction_sq_lower"]):
            raise ArithmeticError("Independent correction norm missed the certified interval")
        r.update(scale=scale,independent_correction_sq_lower=independent["lower"],
                 independent_correction_sq_upper=independent["upper"],
                 original_trained_weights_sha256=sha256(source).hexdigest())
        records.append(r)
    saved=ARCHIVE/"results.json"
    if record:
        saved.write_bytes(write_json(records))
    elif json.loads(saved.read_bytes())!=json.loads(write_json(records)):
        raise ArithmeticError("Enrichment replay changed")
    print("Verified two saved FEM fields plus trained-network corrections "
          "(one common background), with a second correction-norm integration.")
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true",help="create deterministic development evidence")
    parser.add_argument("--field",type=Path,help="saved conforming completion_fem field")
    parser.add_argument("--weights",type=Path,help="frozen physical/resistance neural correction")
    args=parser.parse_args()
    if args.field is None and args.weights is None:
        check(record=args.record)
    elif args.field is None or args.weights is None or args.record:
        parser.error("Supply both field and weights to evaluate a new sum")
    else:
        print(json.dumps(certify_enriched(args.field,args.weights),default=str,indent=2))


if __name__=="__main__":
    main()
