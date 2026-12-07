"""Reconstruct all paired delivery costs and speed claims from measured requests."""
from fractions import Fraction as F
import json
from statistics import median

from completion_benchmark import cases, jobs
from phase7_benchmark import write_rows


def read_trials(folder):
    return [json.loads(p.read_bytes()) for p in sorted(folder.glob("*.json"))]


def summarize(out,to,protocol):
    cold,batch=read_trials(out/"cold"),read_trials(out/"batch")
    n=protocol["rounds"]
    workload=jobs(protocol)
    if len(cold)!=n*len(workload) or len(batch)!=4*n:
        raise ValueError("Incomplete benchmark blocks")
    allrows,bykey=[],{}
    for trial in cold:
        base={r["route"]:r for r in trial["requests"]}
        case,c=base["new"]["case"],base["new"]["coordinate"]
        if len(base)!=len(trial["requests"]) or not {"direct","new","legacy"}<=base.keys():
            raise ValueError("Incomplete cold routes")
        for m in ("new","legacy"):
            success=base[m]["net"]["decision"]=="certified"
            if success!=("matched_"+m in base) or (success and
                F(base["matched_"+m]["target_sq"])!=F(base[m]["net"]["upper_sq"])):
                raise ValueError("Inconsistent exact matched FEM target")
        for m,r in base.items():
            bykey[trial["round"],case,c,m]=r
            net=r.get("net",{})
            fem=r.get("fem",{})
            train=trial["training_seconds"] if net else 0
            allrows.append(dict(round=trial["round"],case=case,coordinate=c,route=m,
                seconds=r["seconds"],training_seconds=train,including_training_seconds=train+r["seconds"],
                decision=net.get("decision",fem.get("decision")),delivered=r["delivered"],
                fallback=r["fallback"],cert_seconds=r["cert_seconds"],fem_seconds=r["fem_seconds"],
                D=net.get("D"),U=net.get("U"),net_lower_sq=net.get("lower_sq"),net_upper_sq=net.get("upper_sq"),
                target_sq=r["target_sq"],delivered_upper_sq=r["returned_upper_sq"],field=r["returned_id"],
                F_width=net.get("F_width"),C_width=net.get("C_width"),oscillation=net.get("oscillation"),
                nodes=net.get("nodes"),panels=net.get("panels"),F_seconds=net.get("f_seconds"),
                reconstruction_seconds=net.get("c_seconds"),primal_dofs=net.get("primal_dofs"),
                flux_dofs=net.get("flux_dofs"),local_gaps=net.get("local_gaps"),
                fem_dofs=fem.get("primal_dofs"),fem_flux_dofs=fem.get("flux_dofs")))
    write_rows(to/"cold_requests.csv",allrows)
    percase=[]
    for case,c in workload:
        name,a,k,source=case
        for m in ("new","legacy"):
            runs=[bykey[r,name,c,m] for r in range(1,n+1)]
            first=runs[0]["net"]
            if len({(r["net"]["lower_sq"],r["net"]["upper_sq"],r["net"]["weights_sha256"]) for r in runs})!=1:
                raise ValueError("Cold deterministic endpoints differ")
            directs=[bykey[r,name,c,"direct"] for r in range(1,n+1)]
            matched=[bykey[r,name,c,"matched_"+m] for r in range(1,n+1) if (r,name,c,"matched_"+m) in bykey]
            tr=[r["training_seconds"] for r in allrows if (r["case"],r["coordinate"],r["route"])==(name,c,m)]
            percase.append(dict(case=name,interface=a,kappa=k,load=source,coordinate=c,engine=m,
                **{q:first.get(q) for q in ("D","U","lower_sq","upper_sq","decision","stop_reason",
                    "F_lower","F_upper","F_width","C_lower","C_upper","C_width","oscillation",
                    "nodes","panels","primal_dofs","flux_dofs","degrees","local_gaps")},
                cert_seconds=median(r["cert_seconds"] for r in runs),training_seconds=median(tr),
                F_seconds=median(r["net"]["f_seconds"] for r in runs),
                reconstruction_seconds=median(r["net"]["c_seconds"] for r in runs),
                mesh_seconds=median(r["net"]["mesh_seconds"] for r in runs),
                quadrature_seconds=median(r["net"]["quadrature_seconds"] for r in runs),
                fallback_seconds=median(r["fem_seconds"] for r in runs),
                cold_seconds=median(r["seconds"] for r in runs),cold_min=min(r["seconds"] for r in runs),
                cold_max=max(r["seconds"] for r in runs),direct_seconds=median(r["seconds"] for r in directs),
                matched_seconds=median(r["seconds"] for r in matched) if matched else None,
                matched_delivered=all(r["delivered"] for r in matched) if matched else None,
                matched_U=matched[0]["fem"]["U"] if matched else None,delivered=all(r["delivered"] for r in runs)))
    write_rows(to/"case_costs.csv",percase)
    measurements=[]
    for rr in range(1,n+1):
        for c in protocol["coordinates"]:
            group=[r for r in allrows if r["coordinate"]==c and r["round"]==rr]
            for m in ("new","legacy","direct"):
                part=[r for r in group if r["route"]==m]
                matched=[r for r in group if r["route"]=="matched_"+m]
                successes=[r for r in part if r["decision"]=="certified" and r["D"] is not None]
                measurements.append(dict(round=rr,coordinate=c,route=m,count=len(part),
                    certified=len(successes),above=sum(r["decision"]=="above_tolerance" for r in part),
                    undecided=sum(r["decision"]=="undecided" for r in part),
                    delivered=sum(r["delivered"] for r in part),total_seconds=sum(r["seconds"] for r in part),
                    cert_seconds=sum(r["cert_seconds"] for r in part),
                    F_seconds=sum(r["F_seconds"] or 0 for r in part),
                    reconstruction_seconds=sum(r["reconstruction_seconds"] or 0 for r in part),
                    nodes=sum(r["nodes"] or 0 for r in part),
                    fallback_seconds=sum(r["fem_seconds"] for r in part if r["fallback"]),
                    including_training_seconds=sum(r["including_training_seconds"] for r in part),
                    matched_count=len(matched),matched_delivered=sum(r["delivered"] for r in matched),
                    matched_fem_seconds=sum(r["seconds"] for r in matched),
                    successes_seconds=sum(r["seconds"] for r in successes)))
    write_rows(to/"cold_totals.csv",measurements)
    prefixes=[]
    warm=[]
    for trial in batch:
        rows=trial["requests"]
        if len(rows)!=len(workload) or [(r["case"],r["coordinate"]) for r in rows]!=[(p[0],c) for p,c in workload]:
            raise ValueError("Incorrect batch order")
        m=rows[0]["route"]
        for i,r in enumerate(rows,1):
            warm.append(dict(round=trial["round"],position=i,case=r["case"],coordinate=r["coordinate"],
                route=m,seconds=r["seconds"],reused_field=r["reused_field"],delivered=r["delivered"],
                decision=r.get("net",{}).get("decision"),cert_seconds=r.get("cert_seconds",0),
                fallback=r["fallback"],fem_seconds=r.get("fem_seconds",0),field=r["returned_id"],
                upper_sq=r["returned_upper_sq"]))
        for length in (1,2,4,8,12,16,24):
            part=rows[:length]
            prefixes.append(dict(round=trial["round"],route=m,requests=length,
                distinct_PDEs=len({r["case"] for r in part}),reused_fields=sum(r["reused_field"] for r in part),
                delivered=sum(r["delivered"] for r in part),seconds=sum(r["seconds"] for r in part)))
    write_rows(to/"batch_requests.csv",warm)
    write_rows(to/"batch_prefixes.csv",prefixes)
    # Pair within the same round. A smaller median alone is not a registered win.
    claims=[]
    for c in protocol["coordinates"]:
        for m in ("new","legacy"):
            x=[r for r in measurements if r["coordinate"]==c and r["route"]==m]
            y=[r for r in measurements if r["coordinate"]==c and r["route"]=="direct"]
            for label,key in (("cold","total_seconds"),("fresh","including_training_seconds")):
                ds=[b["total_seconds"]-a[key] for a,b in zip(x,y)]
                claims.append(dict(workload=label,coordinate=c,engine=m,requests=len(cases(protocol)),
                    all_delivered=all(a["delivered"]==a["count"] for a in x+y),
                    faster_rounds=sum(d>0 for d in ds),paired_savings_seconds=ds,
                    route_median=median(a[key] for a in x),fem_median=median(a["total_seconds"] for a in y)))
    for m in ("new","legacy"):
        flags=[]
        sizes=(1,2,4,8,12,16,24)
        for s in sizes:
            group={(r["route"],r["round"]):r for r in prefixes if r["requests"]==s}
            x=[group[m,i] for i in range(1,n+1)]
            y=[group["direct",i] for i in range(1,n+1)]
            ds=[b["seconds"]-a["seconds"] for a,b in zip(x,y)]
            delivered=all(a["delivered"]==s for a in x+y)
            flags.append(delivered and all(d>0 for d in ds))
            claims.append(dict(workload="reusable",coordinate="registered_stream",engine=m,requests=s,
                all_delivered=delivered,faster_rounds=sum(d>0 for d in ds),paired_savings_seconds=ds,
                route_median=median(a["seconds"] for a in x),fem_median=median(a["seconds"] for a in y)))
        first=next((s for i,s in enumerate(sizes) if all(flags[i:])),None)
        for row in claims:
            if row["workload"]=="reusable" and row["engine"]==m:
                row["first_sustained_measured_break_even"]=first
    write_rows(to/"cost_claims.csv",claims)
    for c in protocol["coordinates"]:
        for m in ("new","legacy"):
            for rr in range(1,n+1):
                for case,_,_,_ in cases(protocol):
                    r=bykey[rr,case,c,m]
                    if r["fallback"]!=(r["net"]["decision"]!="certified"):
                        raise ValueError("Noncertified cold input must run FEM")
    return percase,measurements,prefixes
