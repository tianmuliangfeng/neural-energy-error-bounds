"""Certify a frozen two-hidden-layer temperature using verified local defects."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

from completion_fem import get_witness
from completion_load import oscillation, projected_modes, sqrt_upper
from completion_quadrature import Integration, hermite_rule
from phase5_certify import decision, root_text
from phase5_data import DiffusionCase, network_from_data, ratio
from phase5_integral import clear_caches as clear_legacy_rule
from phase5_pde import clear_caches, compliance_bounds
from phase8_cert import strip_integral


def norm_interval(fl,fu,cl,cu,delta,bits):
    low,high=max(F(0),fl+cl),fu+cu
    if fl>fu or cl>cu or high<low or delta<0:
        raise ArithmeticError("Invalid primal-dual enclosure")
    if not delta:
        return low,high
    den=1<<bits
    lower_sqrt=F(isqrt((low.numerator<<(2*bits))//low.denominator),den)
    return max(F(0),lower_sqrt-delta)**2,(sqrt_upper(high,bits)+delta)**2


def decode(path):
    blob=Path(path).read_bytes()
    payload=json.loads(blob)
    network=network_from_data(payload)
    coordinate=payload.get("coordinate","physical")
    if network["architecture"]!="dense_tanh2" or coordinate not in ("physical","resistance"):
        raise ValueError("Require a fully connected two-hidden-layer tanh field")
    return (ratio(payload["interface"]),ratio(payload["kappa"]),payload["load"],
            network,coordinate,sha256(blob).hexdigest())


def record(fl,fu,cl,cu,delta,bits,tolerance):
    low,high=norm_interval(fl,fu,cl,cu,delta,bits)
    return dict(F_lower=fl,F_upper=fu,F_width=fu-fl,C_lower=cl,C_upper=cu,C_width=cu-cl,
                oscillation=delta,lower_sq=low,upper_sq=high,D=root_text(low,upward=False),
                U=root_text(high,upward=True),decision=decision(low,high,tolerance),
                ratio_proven=high<=4*low)


def legacy(a,k,load,net,coordinate,tol,degree,n,bits,max_panels,cache):
    case=DiffusionCase(a,k,projected_modes(a,load,n))
    start=perf_counter()
    val=strip_integral(case,net,coordinate,0,1,f_width=F(1,10**6),max_panels=max_panels,
                       bits=bits,order=12)
    f_seconds=perf_counter()-start
    start=perf_counter()
    key=(a,k,case.loads,degree)
    pdes=cache.setdefault("legacy_compliance",{})
    if key not in pdes:
        pdes[key]=compliance_bounds(a,k,case.loads,degree)
    bounds=pdes[key]
    delta=oscillation(a,k,load,n)
    result=record(val["lower"],val["upper"],bounds["lower"],bounds["upper"],delta,bits,tol)
    result.update(f_seconds=f_seconds,c_seconds=perf_counter()-start,
                  nodes=val["node_evaluations"],panels=val["panels"],history=[],
                  field=None,local_gaps=None,load_degree=n,degrees=[degree,degree],
                  primal_dofs=bounds["primal_dofs"],flux_dofs=bounds["flux_dofs"],
                  stop_reason=val["stop_reason"],quadrature_radius=val["truncation_radius"],
                  quadrature_width=val["quadrature_width"],mesh_seconds=val["mesh_seconds"],
                  quadrature_seconds=val["quadrature_seconds"])
    return result


def certify_file(path, *, tolerance=F(3,200),cache=None,engine="adaptive",max_degree=10,
                 load_degree=6,max_load_degree=12,max_panels=2048,bits=70,gauss_nodes=6,
                 max_steps=40,legacy_degree=6,exact=False,require_ratio=False):
    start=perf_counter()
    a,k,load,net,coord,digest=decode(path)
    tol=ratio(tolerance)
    if tol<=0 or type(max_steps)!=int or max_steps<1 or type(max_panels)!=int or max_panels<2:
        raise ValueError("Positive tolerance, positive stage budget and at least two panels required")
    if type(load_degree)!=int or type(max_load_degree)!=int or not 0<=load_degree<=max_load_degree:
        raise ValueError("Invalid data projection degree budget")
    if type(max_degree)!=int or max_degree<2:
        raise ValueError("Require a witness degree budget of at least two")
    cache={} if cache is None else cache
    if engine=="legacy":
        if "legacy_rule_ready" not in cache:
            clear_legacy_rule()
            clear_caches()
            cache["legacy_rule_ready"]=True
        result=legacy(a,k,load,net,coord,tol,legacy_degree,load_degree,80,max_panels,cache)
    elif engine=="adaptive":
        if "quadrature_ready" not in cache:
            hermite_rule.cache_clear()
            cache["quadrature_ready"]=True
        result=adaptive(a,k,load,net,coord,tol,cache,max_degree,load_degree,max_load_degree,
                        max_panels,bits,gauss_nodes,max_steps,exact,require_ratio)
    else:
        raise ValueError("Unknown certificate engine")
    result.update(engine=engine,coordinate=coord,weights_sha256=digest,interface=a,kappa=k,load=load,
                  tolerance=tol,seconds=perf_counter()-start)
    return result


def adaptive(a,k,load,net,coord,tol,cache,degree,n,nmax,cap,bits,gn,budget,exact,require_ratio):
    # Each numerical operation measures its own cold/read or genuine cache lookup time.
    f_seconds=c_seconds=0.
    nodes=0
    mesh_seconds=quad_seconds=0.
    history=[]
    integ=None
    target=2*tol**2
    action="initial"
    for iteration in range(budget):
        t=perf_counter()
        witness=get_witness(a,k,load,n,state=cache.setdefault("fem",{}),exact=exact)
        data=witness.current()
        cl,cu=data["primal_score"],data["dual_energy"]
        if cu-cl!=sum(data["local_gaps"]):
            raise ArithmeticError("Local nonnegative contributions fail global gap identity")
        c_seconds+=perf_counter()-t
        if action in ("initial","data","F"):
            t=perf_counter()
            if integ is None:
                geom=DiffusionCase(a,k,projected_modes(a,load,n))
                integ=Integration(geom,net,coord,bits=bits,n=gn)
            old_nodes=integ.nodes
            old_mesh,old_quad=integ.mesh_seconds,integ.quad_seconds
            fl,fu=integ.tighten(target,cap)
            nodes+=integ.nodes-old_nodes
            mesh_seconds+=integ.mesh_seconds-old_mesh
            quad_seconds+=integ.quad_seconds-old_quad
            f_seconds+=perf_counter()-t
        delta=data["oscillation"]
        r=record(fl,fu,cl,cu,delta,bits,tol)
        history.append(dict(action=action,degrees=data["degrees"],load_degree=n,
                            local_gaps=data["local_gaps"],F_width=fu-fl,C_width=cu-cl,
                            oscillation=delta,panels=len(integ.queue),nodes=nodes,
                            lower_sq=r["lower_sq"],upper_sq=r["upper_sq"]))
        if r["decision"]!="undecided" and (not require_ratio or r["ratio_proven"]):
            reason="decision"
            break
        if iteration+1==budget:
            reason="step_budget"
            break
        # The additional squared uncertainty caused by data oscillation can be
        # compared directly with the two other widths, all in energy-squared units.
        origlo,orighi=norm_interval(fl,fu,cl,cu,0,bits)
        data_width=(r["upper_sq"]-r["lower_sq"])-(orighi-origlo)
        candidates=[]
        if load=="reciprocal" and n<nmax:
            candidates.append((data_width, "data"))
        if min(witness.degrees)<degree:
            candidates.append((cu-cl,"witness"))
        if len(integ.queue)<cap and 2*integ.radius>F(1,integ.unit):
            candidates.append((fu-fl,"F"))
        if not candidates:
            reason="budget_exhausted"
            break
        _,action=max(candidates)
        if action=="data":
            n=min(n+2,nmax)
            integ=None
        elif action=="F":
            # A reduction in the analytic target has to force at least one split.
            target=min(target/8,integ.radius/4)
        else:
            t=perf_counter()
            if not witness.refine(degree):
                raise ArithmeticError("No witness enrichment despite eligible patch")
            c_seconds+=perf_counter()-t
    r.update(field=data["field"],local_gaps=data["local_gaps"],degrees=data["degrees"],
             load_degree=n,primal_dofs=data["primal_dofs"],flux_dofs=data["flux_dofs"],
             history=history,nodes=nodes,panels=len(integ.queue),f_seconds=f_seconds,c_seconds=c_seconds,
             stop_reason=reason,mesh_seconds=mesh_seconds,quadrature_seconds=quad_seconds,
             quadrature_radius=integ.radius,quadrature_width=(fu-fl)-2*integ.radius)
    return r


def fair_enclosures(path, *, tolerance=F(3,200),gauss_nodes=6):
    """Yield rigorous stages with exact witness solves, increasing both p's without a cap.

    For fixed outer stage refine until a verified F-width is reached; restart
    arithmetic at increasing precision if needed. This is a convergence path,
    not a cost promise. Its states are independent of the finite-budget trials.
    """
    a,k,load,net,coord,digest=decode(path)
    tol=ratio(tolerance)
    stage=0
    while True:
        n=4+stage if load=="reciprocal" else 0
        # Coefficient and quadrature roundoff cannot set an absolute noise floor.
        witness=get_witness(a,k,load,n,exact=True)
        while min(witness.degrees)<2+stage:
            witness.refine()
        data=witness.current()
        target=F(1,1<<(8+stage))
        geom=DiffusionCase(a,k,projected_modes(a,load,n))
        bits,level=64+stage,0
        while True:
            integ=Integration(geom,net,coord,bits=bits,n=gauss_nodes)
            integ.uniform_level(level)
            fl,fu=integ.tighten(target/2,len(integ.queue))
            if fu-fl<=target:
                break
            bits+=max(8,bits//2)
            level+=1
        r=record(fl,fu,data["primal_score"],data["dual_energy"],data["oscillation"],bits,tol)
        yield dict(r,stage=stage,degrees=data["degrees"],field=data["field"],nodes=integ.nodes,
                   bits=bits,panels=len(integ.queue),weights_sha256=digest)
        stage+=1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--engine",choices=("adaptive","legacy"),default="adaptive")
    args=parser.parse_args()
    print(json.dumps(certify_file(args.path,engine=args.engine),default=str,indent=2))
