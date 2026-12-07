"""Post-decision audit of all distinct enclosures, output fields and exact gates."""
from fractions import Fraction as F
import json

from completion_benchmark import cases, jobs, weight_path
from completion_cert import certify_file, norm_interval
from completion_fem import audit_field
from completion_load import oscillation, projected_modes
from completion_reference import cheb_projection, polynomial_compliance, projected_reference
from completion_summary import read_trials
from modal_core import at
from phase5_certify import decision
from phase7_benchmark import json_bytes, write_rows


def reference_check():
    from phase7_reference import constant_compliance
    a,k=F(2,5),F(2)
    series=polynomial_compliance(a,k,(F(1),),96,1,0)
    closed=constant_compliance(a,k)
    assert series[0]<=closed[0]<=closed[1]<=series[1]
    for degree in (0,3,6,12):
        modes=projected_modes(a,"reciprocal",degree)
        poly,_=cheb_projection(degree)
        for x,y in ((F(1,7),F(3,7)),(F(5,7),F(1,4)),(a,F(1))):
            t=x/a if x<=a else (x-a)/(1-a)
            separated=sum(at(m.left if x<=a else m.right,t)*at(m.y,y) for m in modes)
            assert separated==at(poly,x+y-1)
    return dict(constant_compliance=closed,modal_interval=series,source_degrees=[0,3,6,12])


def audit(out,protocol,dest,*,recertify):
    cold_blocks=read_trials(out/"cold")
    batch_blocks=read_trials(out/"batch")
    wanted={(case[0],coord) for case,coord in jobs(protocol)}
    for rr in range(1,protocol["rounds"]+1):
        current=[b["requests"] for b in cold_blocks if b["round"]==rr]
        if len(current)!=len(wanted) or {(rs[0]["case"],rs[0]["coordinate"]) for rs in current}!=wanted:
            raise ValueError("Cold round has missing or duplicate cases")
        for rs in current:
            rows={r["route"]:r for r in rs}
            required={"new","legacy","direct"}
            for route in ("new","legacy"):
                net=rows[route]["net"]
                if net["decision"]=="certified":
                    key="matched_"+route
                    required.add(key)
                    if F(rows[key]["target_sq"])!=F(net["upper_sq"]):
                        raise ValueError("Matched FEM target differs from the network bound")
            if len(rs)!=len(required) or set(rows)!=required:
                raise ValueError("Missing or duplicate delivery route")
            new,old=rows["new"]["net"],rows["legacy"]["net"]
            if new["load_degree"]==old["load_degree"]:
                if max(F(new["F_lower"]),F(old["F_lower"]))>min(F(new["F_upper"]),F(old["F_upper"])):
                    raise ArithmeticError("The two neural quadratures produced disjoint enclosures")
        batches=[b["requests"] for b in batch_blocks if b["round"]==rr]
        if len(batches)!=4 or {rs[0]["route"] for rs in batches}!={"new","legacy","direct","assess"}:
            raise ValueError("Missing or duplicate batch route")
        for rs in batches:
            if [(r["case"],r["coordinate"]) for r in rs]!=[(c[0],s) for c,s in jobs(protocol)]:
                raise ValueError("Incomplete or reordered reusable stream")
    blocks=cold_blocks+batch_blocks
    info={case:(F(a),F(k),load) for case,a,k,load in cases(protocol)}
    tolerance=F(protocol["tolerance"])
    seen_net=set()
    seen_fields={}
    lines=[]
    true_energy={}
    for name,(a,k,load) in info.items():
        rl,ru=projected_reference(a,k,load,12)
        true_energy[name]=norm_interval(F(0),F(0),rl,ru,oscillation(a,k,load,12),100)
    for block in blocks:
        previous={}
        for r in block["requests"]:
            name,c=r["case"],r["coordinate"]
            a,k,load=info[name]
            if r["delivered"] and F(r["returned_upper_sq"])>F(r["target_sq"]):
                raise ValueError("Delivered field misses the target")
            if not (out/r["returned_id"]).is_file():
                raise ValueError("Actual returned field or predictor file absent")
            if r["reused_field"]:
                if previous.get(name)!=(r["returned_id"],r["returned_upper_sq"]):
                    raise ValueError("Wrong prior field reused for this PDE")
                continue
            if r["delivered"]:
                previous[name]=(r["returned_id"],r["returned_upper_sq"])
            net=r.get("net")
            if net:
                key=(name,c,net["engine"],net["lower_sq"],net["upper_sq"],r.get("net_field"))
                if key not in seen_net:
                    seen_net.add(key)
                    assert net["decision"]==decision(F(net["lower_sq"]),F(net["upper_sq"]),tolerance)
                    n=int(net["load_degree"])
                    p0,p1=projected_reference(a,k,load,n)
                    C0,C1=F(net["C_lower"]),F(net["C_upper"])
                    cl,cu=norm_interval(F(0),F(0),C0,C1,oscillation(a,k,load,n),100)
                    tl,tu=true_energy[name]
                    if max(cl,tl)>min(cu,tu):
                        raise ArithmeticError("Independent true-source compliance is incompatible")
                    if max(p0,C0)>min(p1,C1):
                        raise ArithmeticError("Independent Fourier and online energy enclosures disjoint")
                    lo,hi=norm_interval(F(net["F_lower"]),F(net["F_upper"]),max(p0,C0),min(p1,C1),
                                        oscillation(a,k,load,n),100)
                    if max(lo,F(net["lower_sq"]))>min(hi,F(net["upper_sq"])):
                        raise ArithmeticError("Independently transferred error bounds are disjoint")
                    if "net_field" in r:
                        ref=r["net_field"]
                        if ref not in seen_fields:
                            seen_fields[ref]=audit_field(a,k,json.loads((out/ref).read_bytes()),load)
                        f=seen_fields[ref]
                        if (f["primal_score"],f["dual_energy"])!=(C0,C1):
                            raise ArithmeticError("Network witnesses differ from reported primal/dual energies")
                    lines.append(dict(case=name,coordinate=c,engine=net["engine"],net_field=r.get("net_field"),
                        projected_C_lower=p0,projected_C_upper=p1,true_C_lower=tl,true_C_upper=tu,
                        tightened_lower_sq=lo,tightened_upper_sq=hi,
                        decision=net["decision"],load_degree=n,oscillation=net["oscillation"]))
            if "fem_field" in r:
                ref=r["fem_field"]
                f=r["fem"]
                if ref not in seen_fields:
                    seen_fields[ref]=audit_field(a,k,json.loads((out/ref).read_bytes()),load)
                checked=seen_fields[ref]
                if any(checked[key]!=F(f[key]) for key in ("primal_score","dual_energy","upper_sq","eta_sq","oscillation")):
                    raise ArithmeticError("FEM field failed independent integration")
                p0,p1=projected_reference(a,k,load,int(f["load_degree"]))
                if p1<checked["primal_score"] or p0>checked["dual_energy"]:
                    raise ArithmeticError("FEM field incompatible with Fourier compliance")
                if (F(f["upper_sq"])<=F(r["target_sq"]))!=(f["decision"]=="certified"):
                    raise ArithmeticError("FEM stopping decision mismatch")
    if recertify:
        cold={(r["case"],r["coordinate"],r["route"]):r for block in read_trials(out/"cold")
              for r in block["requests"] if block["round"]==1 and r["route"] in ("new","legacy")}
        for (name,a,k,source),c in jobs(protocol):
            for route,engine in (("new","adaptive"),("legacy","legacy")):
                config=protocol["network_options" if route=="new" else "legacy_options"]
                rebuilt=certify_file(weight_path(out,name,c),engine=engine,tolerance=tolerance,**config)
                original=cold[name,c,route]["net"]
                for key in ("weights_sha256","decision","lower_sq","upper_sq","F_lower","F_upper",
                            "C_lower","C_upper","nodes","panels","oscillation"):
                    if str(rebuilt[key])!=str(original[key]):
                        raise ValueError(f"Recomputed {name}/{c}/{route} differs in {key}")
            print(f"Independently replayed certificates for {name} {c}.",flush=True)
    write_rows(dest/"fourier_audit.csv",lines)
    (dest/"field_audit.json").write_bytes(json_bytes(seen_fields))
    print(f"Verified {len(lines)} distinct network certificates and {len(seen_fields)} distinct FE witnesses.",flush=True)
