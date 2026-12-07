r"""Post-hoc direct regional gradient integration, using the Python standard library.

With k=n*pi (odd n), t the distance from the external vertical boundary and L
the material length, subtract the particular y*(1-y)/(2*a). The leading
x-boundary terms in U_n are 4/k**3 times
   -exp(-k*t)/a + (2/(1+kappa)-1/a)*exp(-k*(L-t)).
Sum their spatial derivatives analytically using
   sum_odd z**n/n**2 = (Li2(z)-Li2(-z))/2,
with z=exp(-pi*d+i*pi*y). Only an exponentially decreasing series remains.
The residual coefficients are the exact transmission amplitudes minus these
leading terms; 'de', 'dh', and 'se' in reference_rows implement the differences.
Every cut and each material boundary is a true quadrature edge.

For both derivative components, the omitted analytic residual beyond cutoff M
is bounded by 4/pi**2 * (16/a_min + 80/(1+kappa)) *
r**(M+1)/((M+1)**2*(1-r)), r=exp(-pi*min(alpha,1-alpha)). Indeed the
relative coth correction is at most 2*r**(2*n)/(1-r**(2*n)), the tanh
correction at most 2*r**n, and the normalized trace differs from 2/(1+kappa)
by at most 8*r**n/(1+kappa) when r**n <= 1/2. The additional factors
1/(1+exp(-k*L)) and 1/(1-exp(-2*k*L)) have errors of the same order.
The CSV reports a binary64 evaluation of the analytic tail bound. The final
direct energy is a numerical check; quadrature stability is empirical and
does not replace the archived rigorous regional interval.
"""

import argparse
import cmath
import csv
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
import json
from math import comb, cos, exp, factorial, pi, sin, tanh
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent / "phase8"
REGIONS = ("left_interior","interface_strip","right_interior")
# Uniform rule, independent of the regional certificate. Increase spatial resolution
# and the residual Fourier cutoff together, until the last TWO changes meet this goal.
LEVELS = ((1,15),(2,23),(4,31),(8,39),(16,47),(32,55),(48,63),(64,71))
TARGET = 1.e-9


def bernoulli_coefficients():
    b = [F(1)]
    for n in range(1,43):
        b.append(-sum(comb(n+1,j)*b[j] for j in range(n))/(n+1))
    return [float(b[n]/factorial(n+1)) for n in range(2,43,2)]


BERNOULLI = bernoulli_coefficients()


def dilog(z):
    """Li2(z) on the unit disk. Map the expansion point away from z=1."""
    complement = abs(1-z)<0.5
    t = 1-z if complement else z
    w = -cmath.log(1-t)
    w2 = w*w
    p = BERNOULLI[-1]
    for c in reversed(BERNOULLI[:-1]):
        p = c+w2*p
    value = w*(1-w/4+w2*p)
    return pi*pi/6-cmath.log(z)*cmath.log(1-z)-value if complement else value


def odd_series(z):
    return (dilog(z)-dilog(-z))/2


@cache
def gauss(a,b,panels):
    # 12-point Gauss-Legendre, split at material boundaries before this call.
    out = []
    for i in range(12):
        z = cos(pi*(i+.75)/12.5)
        for _ in range(12):
            p,prev = z,1.
            for j in range(2,13):
                p,prev = ((2*j-1)*z*p-(j-1)*prev)/j,p
            derivative = 12*(z*p-prev)/(z*z-1)
            delta = p/derivative
            if abs(delta)<2e-16:
                break
            z -= delta
        out.append(((1+z)/2,1/((1-z*z)*derivative**2)))
    h = (b-a)/panels
    return [(a+h*(j+t),h*w) for j in range(panels) for t,w in out]


def reference_rows(alpha, kappa, x0, x1, right, panels, cutoff):
    ys = gauss(0.,1.,2*panels)
    # The exact solution is even about y=1/2. Reflect only its derivatives.
    # Predictions on the upper half still use the actual frozen network.
    lower = ys[:len(ys)//2]
    rot = [complex(cos(pi*y),sin(pi*y)) for y,_ in lower]
    length,orientation,a = (1-alpha,-1,kappa) if right else (alpha,1,1.)
    amplitude = 2/(1+kappa)
    modes = []
    for n in range(1,cutoff+1,2):
        k=n*pi
        h = (tanh(k*alpha/2)+tanh(k*(1-alpha)/2))/(1/tanh(k*alpha)+kappa/tanh(k*(1-alpha)))
        e=exp(-k*length)
        # Subtract the explicitly summed limiting image amplitudes, leaving
        # exponentially small coefficients rather than an algebraic Fourier tail.
        de = -e/((1+e)*a)
        dh = (h-amplitude+amplitude*e*e)/(1-e*e)
        se = h*e/(1-e*e)
        modes.append((k,4/(k*k),de,dh,se,[sin(k*y) for y,_ in lower],[cos(k*y) for y,_ in lower]))
    for x,wx in gauss(x0,x1,panels):
        t = 1-x if right else x
        ext,intf = exp(-pi*t),exp(-pi*(length-t))
        ux,uy = [],[]
        for z,(y,_) in zip(rot,lower):
            outer = odd_series(ext*z)/a
            inner = (amplitude-1/a)*odd_series(intf*z)
            ux.append(orientation*(4/pi**2)*(outer.imag+inner.imag))
            uy.append((1-2*y)/(2*a)+(4/pi**2)*(-outer.real+inner.real))
        for k,c,de,dh,se,ss,cs in modes:
            ex,ei = exp(-k*t),exp(-k*(length-t))
            dx = orientation*c*(de*(ex-ei)+dh*ei+se*ex)
            dy = c*(-de*(ex+ei)+dh*ei-se*ex)
            for j in range(len(lower)):
                ux[j] += dx*ss[j]
                uy[j] += dy*cs[j]
        yield x,wx,ys,ux+ux[::-1],uy+[-g for g in reversed(uy)]


def inputs(payload):
    def vec(v): return tuple(float(F(c)) for c in v)
    return (tuple(vec(r) for r in payload["W1"]),vec(payload["b1"]),
            tuple(vec(r) for r in payload["W2"]),vec(payload["b2"]),
            vec(payload["w3"]),float(F(payload["b3"])),payload.get("coordinate","physical"))


def row_error(data, alpha,kappa,a,x,ys,ux,uy):
    w,b,v,c,o,bias,coord = data
    t,slope = x,1.
    if coord=="resistance":
        resistance = alpha+(1-alpha)/kappa
        t = (min(x,alpha)+max(0,x-alpha)/kappa)/resistance
        slope = 1/(a*resistance)
    pre = [p*t+u for (p,_),u in zip(w,b)]
    (p0,q0),(p1,q1),(p2,q2),(p3,q3) = w
    bx = t*(1-t)
    result = 0.
    for (y,wy),gx,gy in zip(ys,ux,uy):
        h0,h1 = tanh(pre[0]+q0*y),tanh(pre[1]+q1*y)
        h2,h3 = tanh(pre[2]+q2*y),tanh(pre[3]+q3*y)
        net = bias
        a0=a1=a2=a3=0.
        for (r0,r1,r2,r3),bb,co in zip(v,c,o):
            h = tanh(bb+r0*h0+r1*h1+r2*h2+r3*h3)
            net += co*h
            d = co*(1-h*h)
            a0+=d*r0
            a1+=d*r1
            a2+=d*r2
            a3+=d*r3
        a0*=1-h0*h0
        a1*=1-h1*h1
        a2*=1-h2*h2
        a3*=1-h3*h3
        tx = a0*p0+a1*p1+a2*p2+a3*p3
        ty = a0*q0+a1*q1+a2*q2+a3*q3
        by = y*(1-y)
        dx = slope*by*((1-2*t)*net+bx*tx)
        dy = bx*((1-2*y)*net+by*ty)
        result += wy*a*((gx-dx)**2+(gy-dy)**2)
    return result


def piece_values(alpha,kappa,pieces,panels,cutoff,arms):
    values={key:0. for key in arms}
    for x0,x1,right in pieces:
        a = kappa if right else 1.
        for x,wx,ys,ux,uy in reference_rows(alpha,kappa,x0,x1,right,panels,cutoff):
            for key,data in arms.items():
                values[key]+=wx*row_error(data,alpha,kappa,a,x,ys,ux,uy)
    return values


def generate(root, prior=()):
    archive=root/"evidence"
    source=archive/"regional_audit.csv"
    with source.open(encoding="utf-8",newline="") as f:
        audits=list(csv.DictReader(f))
    cases = dict.fromkeys(r["case"] for r in audits)
    histories = {(r["case"],r["coordinate"],r["training"],r["region"]):
                 [float(r[f"level_{i+1}_sq"]) for i in range(len(LEVELS)) if r.get(f"level_{i+1}_sq")]
                 for r in prior}
    rows=[]
    for case in cases:
        selected=[r for r in audits if r["case"]==case]
        arms={}
        for r in selected:
            key=(r["coordinate"],r["training"])
            if key not in arms:
                weights=(archive/"weights"/f"{case}_{key[0]}_{key[1]}.json").read_bytes()
                network=json.loads(weights)
                alpha,kappa = float(F(network["interface"])),float(F(network["kappa"]))
                arms[key]=inputs(network),sha256(weights).hexdigest()
        for region in REGIONS:
            group=[r for r in selected if r["region"]==region]
            x0,x1 = (float(F(group[0][n])) for n in ("xlo","xhi"))
            pieces=[(x0,min(x1,alpha),False)] if x0<alpha else []
            if x1>alpha: pieces.append((max(x0,alpha),x1,True))
            hist={k:list(histories.get((case,*k,region),[])) for k in arms}
            active={k:dat for k,(dat,_) in arms.items()}
            for j,(panels,cutoff) in enumerate(LEVELS):
                for k in list(active):
                    h=hist[k]
                    if len(h)>=3 and max(abs(h[-1]-h[-2]),abs(h[-2]-h[-3]))<=TARGET:
                        del active[k]
                if not active: break
                pending={k:dat for k,dat in active.items() if len(hist[k])==j}
                if not pending: continue
                vals=piece_values(alpha,kappa,pieces,panels,cutoff,pending)
                for key,v in vals.items():
                    h=hist[key]
                    h.append(v)
                    if len(h)>=3 and max(abs(h[-1]-h[-2]),abs(h[-2]-h[-3]))<=TARGET:
                        del active[key]
                if not active: break
            for source_row in group:
                coord,tr=key=source_row["coordinate"],source_row["training"]
                values=hist[key]
                panels,cutoff=LEVELS[len(values)-1]
                lo=F(source_row["lower_sq"])
                hi=F(source_row["upper_sq"])
                val=F.from_float(values[-1])
                distance=max(F(0),val-hi,lo-val)
                m = min(alpha,1-alpha)
                # Pointwise bound for the omitted exponentially small residual series.
                r=exp(-pi*m)
                residual=4/pi**2*(16/min(1.,kappa)+80/(1+kappa))*r**(cutoff+1)/((cutoff+1)**2*(1-r))
                record=dict(case=case,coordinate=coord,training=tr,region=region,
                            weights_sha256=arms[key][1],lower_sq=lo,upper_sq=hi,
                            initial_fine_sq=source_row["fine_direct_sq"],final_direct_sq=repr(float(val)),
                            final_distance_sq=repr(float(distance)),inside_certified_interval=not distance,
                            final_x_panels_per_piece=panels,final_y_panels=2*panels,gauss_order=12,
                            residual_mode_cutoff=cutoff,analytic_gradient_tail_bound=repr(residual),
                            final_difference_sq=repr(abs(values[-1]-values[-2])),
                            preceding_difference_sq=repr(abs(values[-2]-values[-3])),
                            converged=max(abs(values[-1]-values[-2]),abs(values[-2]-values[-3]))<=TARGET)
                for j in range(len(LEVELS)):
                    record[f"level_{j+1}_sq"]=repr(values[j]) if j<len(values) else ""
                rows.append(record)
        print(f"Direct-gradient refinement {case} complete.",flush=True)
    return rows


def verify(root=None, *, recompute=False):
    root=ROOT if root is None else Path(root)
    with (root/"direct_refinement.csv").open(encoding="utf-8",newline="") as f:
        records=list(csv.DictReader(f))
    with (root/"evidence"/"regional_audit.csv").open(encoding="utf-8",newline="") as f:
        archive={(r["case"],r["coordinate"],r["training"],r["region"]):r for r in csv.DictReader(f)}
    keys=set()
    for r in records:
        key=tuple(r[k] for k in ("case","coordinate","training","region"))
        if key in keys: raise ArithmeticError("Duplicate refined pair")
        keys.add(key)
        orig=archive[key]
        for name in ("lower_sq","upper_sq"):
            if F(orig[name])!=F(r[name]): raise ArithmeticError("Changed regional endpoint")
        if float(orig["fine_direct_sq"])!=float(r["initial_fine_sq"]):
            raise ArithmeticError("Changed archived coarse-refinement comparison")
        data=(root/"evidence"/"weights"/f"{key[0]}_{key[1]}_{key[2]}.json").read_bytes()
        if sha256(data).hexdigest()!=r["weights_sha256"]: raise ArithmeticError("Changed frozen weights")
        h=[float(r[f"level_{j+1}_sq"]) for j in range(len(LEVELS)) if r.get(f"level_{j+1}_sq")]
        diffs=[abs(a-b) for a,b in zip(h,h[1:])]
        early_stop = any(max(a,b)<=TARGET for a,b in zip(diffs[:-2],diffs[1:-1]))
        if len(h)<3 or h[-1]!=float(r["final_direct_sq"]) or early_stop:
            raise ArithmeticError("Invalid refinement history")
        if (max(diffs[-2:])<=TARGET)!=(r["converged"]=="True"):
            raise ArithmeticError("Changed convergence flag")
        if diffs[-1]!=float(r["final_difference_sq"]) or diffs[-2]!=float(r["preceding_difference_sq"]):
            raise ArithmeticError("Stored differences disagree with level history")
        panels,cutoff=LEVELS[len(h)-1]
        if (int(r["final_x_panels_per_piece"]), int(r["final_y_panels"]),
                int(r["residual_mode_cutoff"])) != (panels,2*panels,cutoff):
            raise ArithmeticError("Final rule disagrees with level history")
        v=F.from_float(h[-1])
        distance=max(F(0),F(r["lower_sq"])-v,v-F(r["upper_sq"]))
        if float(distance)!=float(r["final_distance_sq"]) or (not distance)!=(r["inside_certified_interval"]=="True"):
            raise ArithmeticError("Changed interval distance")
    if keys!=set(archive) or len(keys)!=72: raise ArithmeticError("Missing regional comparison")
    if recompute:
        for row,saved in zip(generate(root),records,strict=True):
            if any(abs(float(row[k])-float(saved[k]))>3e-12 for k in ("final_direct_sq","final_distance_sq")):
                raise ArithmeticError("Direct gradient replay differs")
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    p.add_argument("--extend",action="store_true",help="Extend only unconverged archived regional histories")
    p.add_argument("--recompute",action="store_true")
    args=p.parse_args()
    start=perf_counter()
    if args.record or args.extend:
        prior=verify() if args.extend else ()
        records=generate(ROOT,prior)
        with (ROOT/"direct_refinement.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    rec=verify(recompute=args.recompute)
    print(f"{sum(r['inside_certified_interval']=='True' for r in rec)}/{len(rec)} inside,"
          f" {sum(r['converged']=='True' for r in rec)}/{len(rec)} attained two-step target,"
          f" {perf_counter()-start:.3f} s.",flush=True)
