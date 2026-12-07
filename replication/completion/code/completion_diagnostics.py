"""Post-benchmark one-factor follow-ups on first-round frozen undecided predictors.

The F and C experiments keep the other original interval and data error exactly.
A changed load projection requires fresh F and C. Its quadrature engine, panel
budget, arithmetic and witness spaces are fixed to the original final stage.
Independent follow-ups can each intersect the original true-error interval.
Their standalone costs (including re-reading weights and recomputing the changed
quantity) are excluded from all delivery and training timings.
"""
import csv
from fractions import Fraction as F
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from completion_benchmark import ROOT, weight_path
from completion_cert import decode, record
from completion_fem import WitnessState
from completion_load import oscillation, projected_modes
from completion_quadrature import Integration, hermite_rule
from phase5_certify import decision, root_text
from phase5_data import DiffusionCase
from phase5_integral import clear_caches as clear_old_rule
from phase5_pde import clear_caches as clear_old_witness, compliance_bounds
from phase7_benchmark import json_bytes
from phase8_cert import strip_integral


def intersection(x, y):
    lo,hi=max(x[0],y[0]),min(x[1],y[1])
    if lo>hi:
        raise ArithmeticError("Disjoint rigorous enclosures of the same quantity")
    return lo,hi


def quadrature(case,net,coord,new,bits,nodes_per_axis,width,cap):
    if new:
        hermite_rule.cache_clear()
        integrator=Integration(case,net,coord,bits=bits,n=nodes_per_axis)
        bound=integrator.tighten(width,cap)
        return bound,integrator.nodes,len(integrator.queue)
    clear_old_rule()
    r=strip_integral(case,net,coord,0,1,f_width=width,max_panels=cap,bits=bits,order=12)
    return (r["lower"],r["upper"]),r["node_evaluations"],r["panels"]


def witness(a,k,source,n,degrees,new):
    if new:
        model=WitnessState(a,k,source,n)
        # Start this independent solve in the declared two-patch spaces.
        model.degrees=tuple(degrees)
        r=model.current()
        return (r["primal_score"],r["dual_energy"]),r["primal_dofs"],r["flux_dofs"],r["field"]
    if degrees[0]!=degrees[1]:
        raise ValueError("The legacy compliance engine uses a common order")
    clear_old_witness()
    r=compliance_bounds(a,k,projected_modes(a,source,n),degrees[0])
    return (r["lower"],r["upper"]),r["primal_dofs"],r["flux_dofs"],None


def diagnose(out,r,factor,protocol):
    original=r["net"]
    a,k,source,net,coord,digest=decode(weight_path(out,r["case"],r["coordinate"]))
    if (digest,coord)!=(original["weights_sha256"],r["coordinate"]):
        raise ValueError("The original undecided weights changed")
    new=r["route"]=="new"
    opts=protocol["network_options"]
    bits=opts["bits"] if new else 80
    tol=F(original["tolerance"])
    n=int(original["load_degree"])
    degrees=tuple(original["degrees"])
    f0=(F(original["F_lower"]),F(original["F_upper"]))
    c0=(F(original["C_lower"]),F(original["C_upper"]))
    original_sq=(F(original["lower_sq"]),F(original["upper_sq"]))
    delta=oscillation(a,k,source,n)
    orig=record(*f0,*c0,delta,bits,tol)
    if (orig["lower_sq"],orig["upper_sq"],orig["decision"])!=(*original_sq,"undecided"):
        raise ValueError("The recorded initial interval or decision could not be reproduced")
    if delta!=F(original["oscillation"]):
        raise ValueError("The recorded data correction differs")

    f,c=f0,c0
    field=None
    nodes=panels=primal_dofs=flux_dofs=0
    target=cap=None
    state="computed"
    width=f0[1]-f0[0]
    if factor=="F":
        if width:
            target=width/8
            cap=max(128,4*int(original["panels"]))
        else:
            state="already_exact"
    elif factor=="C":
        if c0[1]>c0[0]:
            degrees=tuple(p+2 for p in degrees)
        else:
            state="already_exact"
    elif factor=="source":
        if source=="reciprocal":
            n+=2
            delta=oscillation(a,k,source,n)
            # Drive both mesh engines to the original panel budget. Locations
            # can adapt to the new source. Use a positive target for the legacy API.
            target=F(1,2**(bits+16))
            cap=int(original["panels"])
        elif delta==0:
            state="already_exact"
        else:
            raise ValueError("Unrecognized non-exact source")
    else:
        raise ValueError("Unknown one-factor experiment")

    if target is not None:
        case=DiffusionCase(a,k,projected_modes(a,source,n))
        f,nodes,panels=quadrature(case,net,coord,new,bits,opts["gauss_nodes"],target,cap)
    if factor in ("C","source") and state=="computed":
        c,primal_dofs,flux_dofs,field=witness(a,k,source,n,degrees,new)
    raw_f,raw_c=f,c
    if factor=="F":
        f=intersection(f0,f)
    if factor=="C":
        c=intersection(c0,c)
    candidate=record(*f,*c,delta,bits,tol)
    lo,hi=intersection(original_sq,(candidate["lower_sq"],candidate["upper_sq"]))
    endpoint=decision(lo,hi,tol)
    row=dict(case=r["case"],coordinate=coord,route=r["route"],factor=factor,state=state,
             weights_sha256=digest,source=source,tolerance=tol,
             original_decision=orig["decision"],original_D=orig["D"],original_U=orig["U"],
             original_lower_sq=original_sq[0],original_upper_sq=original_sq[1],
             original_F_lower=f0[0],original_F_upper=f0[1],original_C_lower=c0[0],original_C_upper=c0[1],
             original_oscillation=orig["oscillation"],original_degrees=list(original["degrees"]),
             original_load_degree=int(original["load_degree"]),original_nodes=original["nodes"],
             original_panels=original["panels"],load_degree=n,degrees=list(degrees),
             target_F_width=target,panel_cap=cap,nodes=nodes,panels=panels,
             computed_primal_dofs=primal_dofs,computed_flux_dofs=flux_dofs,
             raw_F_lower=raw_f[0],raw_F_upper=raw_f[1],raw_C_lower=raw_c[0],raw_C_upper=raw_c[1],
             F_lower=f[0],F_upper=f[1],F_width=f[1]-f[0],C_lower=c[0],C_upper=c[1],C_width=c[1]-c[0],
             oscillation=delta,candidate_lower_sq=candidate["lower_sq"],candidate_upper_sq=candidate["upper_sq"],
             lower_sq=lo,upper_sq=hi,D=root_text(lo,upward=False),U=root_text(hi,upward=True),
             decision=endpoint,squared_width_reduction=original_sq[1]-original_sq[0]-(hi-lo))
    if field is not None:
        row["field"]=field
    return row


def run_diagnostics(out,dest,*,reuse_times=None):
    """Recompute every endpoint. Supply the archived diagnostic_times.json on replay."""
    out,dest=Path(out),Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/"protocol.json").read_bytes())
    prior=None if reuse_times is None else json.loads(Path(reuse_times).read_bytes())
    rows=[]
    timings={}
    undecided=examined=0
    for path in sorted((out/"cold").glob("*.json")):
        block=json.loads(path.read_bytes())
        if block["round"]!=1:
            continue
        for r in sorted(block["requests"],key=lambda x:x["route"]):
            if r["route"] not in ("new","legacy"):
                continue
            examined+=1
            if r["net"]["decision"]!="undecided":
                continue
            undecided+=1
            for factor in ("F","C","source"):
                key="/".join([r["case"],r["coordinate"],r["route"],factor])
                if key in timings:
                    raise ValueError("Duplicate first-round diagnostic input")
                start=perf_counter()
                row=diagnose(out,r,factor,protocol)
                measured=perf_counter()-start
                seconds=measured if prior is None else prior[key]
                if not isfinite(seconds) or seconds<0:
                    raise ValueError("Invalid stored diagnostic duration")
                timings[key]=seconds
                rows.append(dict(row,additional_seconds=seconds))
    if prior is not None and prior.keys()!=timings.keys():
        raise ValueError("Diagnostic timing keys differ")
    summary=dict(first_round_predictor_assessments=examined,undecided_assessments=undecided,
                 followups=len(rows),newly_determinate={k:sum(r["factor"]==k and r["decision"]!="undecided"
                     for r in rows) for k in ("F","C","source")},rows=rows)
    (dest/"diagnostic_times.json").write_bytes(json_bytes(timings))
    (dest/"diagnostics.json").write_bytes(json_bytes(summary))
    # The short table is deliberately usable even when the cohort is empty.
    cols="case coordinate route factor state original_D original_U original_decision D U decision original_lower_sq original_upper_sq lower_sq upper_sq squared_width_reduction F_width C_width oscillation load_degree degrees nodes panels computed_primal_dofs computed_flux_dofs additional_seconds".split()
    with (dest/"diagnostics.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,cols,lineterminator="\n",extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recomputed {len(rows)} single-factor follow-ups for {undecided} of {examined} first-round predictor assessments.",flush=True)
    return summary
