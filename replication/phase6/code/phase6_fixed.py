"""Post-decision Gauss comparison and a trace bound for the composed feature."""

from fractions import Fraction as F
import hashlib
import json
from math import fsum

from phase5_certify import decision, root_text
from phase5_data import case_from_data
from phase5_fixed import gauss_legendre, polynomial
from phase5_integral import tanh_bounds
from phase6_train import HERE, layer_activations, spike_network


def binary_parameters(net):
    def convert(q):
        return [convert(v) for v in q] if isinstance(q,list) else float(F(q))
    return {k:convert(net[k]) for k in ("W1","b1","W2","b2","w3","b3")}


def fixed_energy(case, network, order=16):
    """One ordinary binary64 tensor Gauss rule per material, with no remainder bound."""
    net=binary_parameters(network)
    rule=[((1+x)/2,w/2) for x,w in gauss_legendre(order)]
    interface=float(case.interface)
    stack=[]
    for left,right,a,side in ((0.,interface,1.,"left"),(interface,1.,float(case.kappa),"right")):
        loads=[([float(c) for c in getattr(m,side)],[float(c) for c in m.y]) for m in case.loads]
        for t,wx in rule:
            x=left+(right-left)*t
            bx=x*(1-x)
            for y,wy in rule:
                by=y*(1-y)
                vals,dx,dy=layer_activations(net,x,y)
                h=fsum([net["b3"]]+[c*v for c,v in zip(net["w3"],vals)])
                hx=fsum(c*v for c,v in zip(net["w3"],dx))
                hy=fsum(c*v for c,v in zip(net["w3"],dy))
                v=bx*by*h
                vx=((1-2*x)*h+bx*hx)*by
                vy=((1-2*y)*h+by*hy)*bx
                f=fsum(polynomial(px,t)*polynomial(py,y) for px,py in loads)
                stack.append((right-left)*wx*wy*(a*(vx*vx+vy*vy)-2*f*v))
    return fsum(stack)


def spike_floor_sq():
    """Lower bound ||grad(spike-base)||² using three cross sections and Cauchy–Schwarz."""
    def section(x):
        lo,hi=tanh_bounds(4*(x-F(1,4)),bits=100)
        a=tanh_bounds(128*lo+2,bits=100)[0]-tanh_bounds(128*hi-2,bits=100)[1]
        b=tanh_bounds(128*hi+2,bits=100)[1]-tanh_bounds(128*lo-2,bits=100)[0]
        return x*(1-x)*a/32,x*(1-x)*b/32
    c,h=F(1,4),F(1,128)
    at_center=section(c)[0]
    # Both intervals lie entirely in the first material (conductivity = 1).
    # The exact integral of [y(1-y)]² on [0,1] is 1/30.
    return sum(max(0,at_center-section(x)[1])**2 for x in (c-h,c+h))/(30*h)


def comparison_rows(decisions):
    """Require the original certificates and verify that the weight file hashes match."""
    rows=[]
    base=None
    for name in ("centered","spike"):
        cert=decisions[name]
        data=(HERE/f"phase6_weights_{name}.json").read_bytes()
        if hashlib.sha256(data).hexdigest()!=cert["weights_sha256"]:
            raise ValueError("Weight bytes differ from the earlier online decision")
        net=json.loads(data)
        case=case_from_data(net)
        if name=="centered":
            base=net
        elif spike_network(base)!=net:
            raise ValueError("Frozen spike differs from the registered two-layer construction")
        for n in (8,16,32,64,128):
            value=F.from_float(fixed_energy(case,net,n))
            low=max(F(0),F(cert["C_lower"])+value)
            high=F(cert["C_upper"])+value
            verdict=decision(low,high,F(cert["tolerance"])) if high>=low else "invalid_squared_interval"
            rows.append(dict(case=name,order=n,nodes=2*n*n,fixed_F=float(value),
                             apparent_D=root_text(low,upward=False),
                             apparent_U=root_text(high,upward=True) if high>=0 else "",
                             apparent_decision=verdict,rigorous_decision=cert["decision"],
                             fixed_inside_rigorous_F=(F(cert["F_lower"])<=value<=F(cert["F_upper"]))))
    return rows
