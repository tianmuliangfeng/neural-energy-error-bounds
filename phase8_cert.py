"""Certified physical and thermal-resistance coordinates for two-layer tanh fields."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from heapq import heapify
import json
from pathlib import Path
from time import perf_counter

from phase5_certify import certify as physical_certificate, decision, root_text
from phase5_data import DiffusionCase, case_from_data, network_from_data, ratio, validate_network
from phase5_integral import Dyadic, _add, _rule, clear_caches as clear_integral
from phase5_pde import clear_caches as clear_pde, compliance_bounds
from phase6_integral import Material, NodeModel, mesh, quadrature, square
from phase6_jets import JetBounds


def resistance(case):
    return case.interface + (1-case.interface)/case.kappa


def mapped(case, x):
    """Physical to resistance coordinate, with identical rational interface traces."""
    left = min(x,case.interface)
    return (left+(x-left)/case.kappa)/resistance(case)


def metric(case, right):
    a = case.kappa if right else F(1)
    R = resistance(case)
    return 1/R, a*a*R, a*R


class ResistanceMaterial(Material):
    """Base model differentiates with respect to s,y. The three factors include dx/ds."""

    def __init__(self, mapped_case, right, model, coefficients):
        super().__init__(mapped_case,right,model)
        self.cx,self.cy,self.jac = map(self.d.point,coefficients)

    def sample(self,s,y):
        d = self.d
        w,ws,wy = self.model.field(s,y)
        energy = _add(d.mul(self.cx,square(ws,d)),d.mul(self.cy,square(wy,d)))
        load = d.mul(self.jac,d.mul(self.forcing(s,y),w))
        return energy[0]-2*load[1],energy[1]-2*load[0]


class ResistanceJets(JetBounds):
    """Use the original layered derivative recursion and the two separate metric factors."""

    def __init__(self, mapped_case,network,bits,order,coefficients):
        super().__init__(mapped_case,network,bits,order)
        self.coefficients = coefficients

    def energy_coefficient(self,rect,right,axis,ranges):
        s0,s1,y0,y1 = rect
        h = (s1-s0,y1-y0)[axis]
        alpha = self.case.interface
        start,width = (alpha,1-alpha) if right else (F(0),alpha)
        alg = self.algebra
        bs,ds = self.bubbles(s0,s1,axis==0)
        by,dy = self.bubbles(y0,y1,axis==1)
        net,ns,ny = self.network_jets(axis,h,*ranges)
        bubble = alg.product(bs,by)
        w = alg.product(bubble,net)
        ws = alg.add(alg.product(alg.product(ds,by),net),alg.product(bubble,ns))
        wy = alg.add(alg.product(alg.product(bs,dy),net),alg.product(bubble,ny))
        force = [0]
        for mode in self.case.loads:
            fs = self.polynomial(mode.right if right else mode.left,(s1-start)/width,
                                 h/width if axis==0 else F(0))
            fy = self.polynomial(mode.y,y1,h if axis==1 else F(0))
            force = alg.add(force,alg.product(fs,fy))
        cx,cy,jac = self.coefficients[right]
        n = self.order
        return (cx*alg.coefficient(ws,ws,n)+cy*alg.coefficient(wy,wy,n)
                +2*jac*alg.coefficient(force,w,n))/self.unit


def strip_integral(case,network,coordinate,xlo,xhi,*,f_width=F(1,10**6),max_panels=8192,
                   order=12,bits=80,strategy="adaptive"):
    """Enclose the integral of physical F over [xlo,xhi] x [0,1], including a crossing."""
    xlo,xhi,target = ratio(xlo),ratio(xhi),ratio(f_width)
    if not (0<=xlo<xhi<=1) or target<=0 or strategy not in ("adaptive","uniform"):
        raise ValueError("Invalid strip, width or refinement strategy")
    if type(bits) is not int or bits<16 or type(max_panels) is not int or max_panels<2:
        raise ValueError("Need at least 16 fraction bits and a budget of at least two rectangles")
    if type(order) is not int:
        raise ValueError("Interpolation order must be an integer")
    validate_network(network)
    if network["architecture"]!="dense_tanh2":
        raise ValueError("A two-hidden-layer tanh network is required")
    start = perf_counter()
    d,rule = Dyadic(bits),_rule(order)
    norm = sum(map(abs,rule[1]))
    model = NodeModel(network,d)
    if coordinate=="resistance":
        geometry = DiffusionCase(mapped(case,case.interface),case.kappa,case.loads)
        coefficients = [metric(case,right) for right in (False,True)]
        jets = ResistanceJets(geometry,network,bits,order,coefficients)
        materials = [ResistanceMaterial(geometry,right,model,coefficients[right]) for right in (False,True)]
        xlo,xhi = mapped(case,xlo),mapped(case,xhi)
    elif coordinate=="physical":
        geometry = case
        jets = JetBounds(case,network,bits,order)
        materials = [Material(case,right,model) for right in (False,True)]
    else:
        raise ValueError("Unknown temperature coordinate")
    items = []
    for right,(left,end) in enumerate(((F(0),geometry.interface),(geometry.interface,F(1)))):
        lo,hi = max(xlo,left),min(xhi,end)
        if lo<hi:
            rect = (lo,hi,F(0),F(1))
            ex,ey = jets.directional(rect,bool(right))
            if ex<ey:
                ex *= norm
            else:
                ey *= norm
            items.append((-(ex+ey),bool(right),rect,ex,ey))
    heapify(items)
    state = items,-sum(item[0] for item in items),len(items)
    mesh_seconds = perf_counter()-start
    quadrature_seconds,node_evaluations = 0.0,0
    remainder_target = target
    while True:
        start = perf_counter()
        state = mesh(geometry,jets,norm,remainder_target,max_panels,strategy,state)
        panels,radius,evaluations = state
        mesh_seconds += perf_counter()-start
        start = perf_counter()
        (low,high),nodes = quadrature(panels,rule,materials)
        quadrature_seconds += perf_counter()-start
        node_evaluations += nodes
        qlo,qhi = F(low,d.unit),F(high,d.unit)
        fl,fu = qlo-radius,qhi+radius
        if fu-fl<=target:
            reason = "requested_width"
            break
        if 2*radius>remainder_target:
            reason = "panel_budget"
            break
        remainder_target = target-(qhi-qlo)
        if remainder_target<=0:
            reason = "rounding_width"
            break
    return dict(lower=fl,upper=fu,width=fu-fl,converged=fu-fl<=target,stop_reason=reason,
                panels=len(panels),nodes=nodes,bound_evaluations=evaluations,
                node_evaluations=node_evaluations,tanh_points=model.tanh.misses,
                truncation_radius=radius,quadrature_width=qhi-qlo,
                mesh_seconds=mesh_seconds,quadrature_seconds=quadrature_seconds)


def certify_file(weights,*,degree=6,f_width=F(1,10**6),max_panels=8192,order=12,bits=80,
                 tolerance=F(3,200),strategy="adaptive"):
    """Cold request, starting with file I/O and ending after rational comparisons."""
    start = perf_counter()
    clear_integral()
    clear_pde()
    blob = Path(weights).read_bytes()
    data = json.loads(blob)
    case,network = case_from_data(data),network_from_data(data)
    coordinate = data.get("coordinate","physical")
    if coordinate not in ("physical","resistance") or network["architecture"]!="dense_tanh2":
        raise ValueError("Expected physical/resistance and a double-hidden tanh network")
    fw,tol = ratio(f_width),ratio(tolerance)
    if coordinate=="physical":
        record = physical_certificate(case,network,degree=degree,f_width=fw,max_panels=max_panels,
                                      order=order,bits=bits,tolerance=tol,strategy=strategy)
    else:
        tick = perf_counter()
        net = strip_integral(case,network,coordinate,0,1,f_width=fw,max_panels=max_panels,
                             bits=bits,order=order,strategy=strategy)
        after_f = perf_counter()
        pde = compliance_bounds(case.interface,case.kappa,case.loads,degree)
        after_c = perf_counter()
        fl,fu,cl,cu = net["lower"],net["upper"],pde["lower"],pde["upper"]
        raw,up = fl+cl,fu+cu
        if fl>fu or cl>cu or up<0:
            raise ArithmeticError("Inconsistent rigorous endpoints")
        low = max(F(0),raw)
        record = dict(decision=decision(low,up,tol),D=root_text(low,upward=False),U=root_text(up,upward=True),
                      lower_sq=low,raw_lower_sq=raw,upper_sq=up,F_lower=fl,F_upper=fu,F_width=fu-fl,
                      C_lower=cl,C_upper=cu,C_width=cu-cl,tolerance=tol,degree=degree,f_target=fw,
                      f_target_met=net["converged"],max_panels=max_panels,bits=bits,
                      architecture=network["architecture"],order=order,strategy=strategy,
                      panel_type="rectangles",f_seconds=after_f-tick,c_seconds=after_c-after_f)
        record.update({k:pde[k] for k in ("route","primal_dofs","flux_dofs")})
        record.update({k:v for k,v in net.items() if k not in ("lower","upper","width","converged")})
    digest = sha256(blob).hexdigest()
    record.update(weights_sha256=digest,case_sha256=digest,coordinate=coordinate,
                  interface=case.interface,kappa=case.kappa,seconds=perf_counter()-start)
    return record


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("--degree",type=int,default=6)
    parser.add_argument("--f-width",type=F,default=F(1,10**6))
    parser.add_argument("--max-panels",type=int,default=8192)
    args = parser.parse_args()
    print(json.dumps(certify_file(**vars(args)),default=str,indent=2))
