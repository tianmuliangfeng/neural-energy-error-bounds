"""Floating-point physical-coordinate Gauss diagnostic for all frozen stress inputs.

This program uses only the Python standard library. Refinement differences are
empirical, and establish no numerical error bound.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Positive nodes and corresponding weights of the 8-point Gauss-Legendre rule.
RULE = (
    (0.18343464249564980494, 0.36268378337836198297),
    (0.52553240991632898582, 0.31370664587788728734),
    (0.79666647741362673959, 0.22238103445337447054),
    (0.96028985649753623168, 0.10122853629037625915),
)


def as_float(value):
    return float(Fraction(value))


def dot_fallback(left, right):
    return sum(x*y for x, y in zip(left, right))


dot = getattr(math, "sumprod", dot_fallback)


def gauss_axis(lo, hi, panels):
    half = (hi-lo)/(2*panels)
    for i in range(panels):
        center = lo+(2*i+1)*half
        for z,w in RULE:
            yield center-half*z, half*w
            yield center+half*z, half*w


class PhysicalModel:
    def __init__(self, data):
        self.alpha = as_float(data["interface"])
        self.kappa = as_float(data["kappa"])
        self.resistance = self.alpha + (1-self.alpha)/self.kappa
        self.mapped = data.get("coordinate", "physical") == "resistance"
        self.reciprocal = data["load"] == "reciprocal"
        if data.get("coordinate","physical") not in ("physical","resistance") or data["load"] not in ("constant","reciprocal"):
            raise ValueError("Unsupported coordinates or forcing")
        self.wt, self.wy = zip(*[list(map(as_float,row)) for row in data["W1"]])
        self.b1 = list(map(as_float,data["b1"]))
        self.w2 = [list(map(as_float,row)) for row in data["W2"]]
        self.w2_transpose = list(zip(*self.w2))
        self.b2 = list(map(as_float,data["b2"]))
        self.w3 = list(map(as_float,data["w3"]))
        self.b3 = as_float(data["b3"])

    def integrate(self, panels):
        # y-dependent quantities are shared between the two physical strips.
        ys = [(y,weight,y*(1-y),1-2*y,[w*y for w in self.wy])
              for y,weight in gauss_axis(0,1,panels)]
        total = []
        for a,lo,hi,t0 in ((1.,0.,self.alpha,0.),
                             (self.kappa,self.alpha,1.,self.alpha/self.resistance)):
            slope = 1/(a*self.resistance) if self.mapped else 1.
            for x,wx in gauss_axis(lo,hi,panels):
                t = t0+(x-lo)*slope if self.mapped else x
                bt,dt = t*(1-t),1-2*t
                base = [w*t+b for w,b in zip(self.wt,self.b1)]
                col = []
                for y,wy,by,dy,y_terms in ys:
                    first = [math.tanh(b+u) for b,u in zip(base,y_terms)]
                    second = [math.tanh(b+dot(row,first)) for b,row in zip(self.b2,self.w2)]
                    n = self.b3+dot(self.w3,second)
                    # Reverse differentiation from the output layer.
                    ds = [w*(1-z*z) for w,z in zip(self.w3,second)]
                    df = [(1-z*z)*dot(weights,ds) for z,weights in zip(first,self.w2_transpose)]
                    nt,ny = dot(self.wt,df),dot(self.wy,df)
                    vx,vy = slope*by*(dt*n+bt*nt),bt*(dy*n+by*ny)
                    v = bt*by*n
                    forcing = 1/(1+x+y) if self.reciprocal else 1.
                    col.append(wy*(a*(vx*vx+vy*vy)-2*forcing*v))
                total.append(wx*math.fsum(col))
        return math.fsum(total)


def inspect(levels, observations):
    protocol = json.loads((HERE/"protocol.json").read_bytes())
    result = []
    for key,spec in protocol["frozen_inputs"].items():
        if spec["cohort"] != "stress":
            continue
        raw = (HERE.parent/spec["path"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"Frozen weight hash changed for {key}")
        boxes = []
        for r,name,method in protocol["schedule"]:
            if name==key:
                receipt = json.loads((observations/f"r{r}_{key}_{method}.json").read_bytes())
                if receipt["weight_sha256"] != digest or (receipt["round"],receipt["method"],receipt["case"]) != (r,method,key):
                    raise ValueError(f"Inconsistent receipt for {key}")
                boxes.extend((Fraction(row["lower"]),Fraction(row["upper"])) for row in receipt["rows"])
        lower,upper = max(l for l,h in boxes),min(h for l,h in boxes)
        if lower>upper:
            raise ArithmeticError(f"Disjoint strict intervals for {key}")
        model = PhysicalModel(json.loads(raw))
        meshes = []
        for n in levels:
            value = model.integrate(n)
            estimate = Fraction.from_float(value)
            meshes.append(dict(panels_per_axis_per_material=n,point_evaluations=2*(8*n)**2,
                               estimate=value,in_archived_intersection=lower<=estimate<=upper,
                               change_from_previous=abs(value-meshes[-1]["estimate"]) if meshes else None))
        result.append(dict(case=key,weights_sha256=digest,number_of_checkpoint_intervals=len(boxes),
                           strict_intersection_lower=str(lower),strict_intersection_upper=str(upper),
                           strict_width_float=float(upper-lower),levels=meshes))
    if len(result)!=6:
        raise ValueError("Expected six registered stress inputs")
    return dict(rule="tensor-product eight-point Gauss-Legendre on uniform physical rectangles per strip",
                arithmetic="Python float, math.tanh, math.fsum and available math.sumprod; successive mesh changes have no validated remainder",
                cases=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels",nargs="+",type=int,default=[16,32,64])
    parser.add_argument("--observations",type=Path,default=HERE/"observations")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if len(args.levels)<2 or args.levels!=sorted(set(args.levels)) or args.levels[0]<1:
        parser.error("Supply at least two strictly increasing positive mesh sizes")
    report=inspect(args.levels,args.observations)
    report_text=json.dumps(report, indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(report_text, encoding="utf-8")
    else:
        print(report_text,end="")
