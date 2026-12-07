"""Sequential cold and reusable delivery trials. No reference solution is imported."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from completion_cert import certify_file
from completion_fem import solve_fem
from completion_train import fit
from phase7_benchmark import json_bytes
from phase7_train import weight_bytes


HERE=Path(__file__).resolve().parent
ROOT=HERE/"completion"


def cases(protocol):
    return [(f"a{ia}_k{ik}_{f}",a,k,f) for ia,a in enumerate(protocol["interfaces"])
            for ik,k in enumerate(protocol["conductivities"]) for f in protocol["sources"]]


def jobs(protocol):
    return [(case,c) for c in protocol["coordinates"] for case in cases(protocol)]


def store_once(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("Conflicting deterministic output: "+str(path))
    else:
        atomic_write(path,data)


def atomic_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def address(out,kind,value):
    blob=json_bytes(value)
    h=sha256(blob).hexdigest()
    path=out/kind/(h+".json")
    store_once(path,blob)
    return path.relative_to(out).as_posix()


def weight_path(out,name,c):
    return out/"weights"/f"{name}_{c}.json"


def inputs(out,protocol):
    for (name,a,k,source),c in jobs(protocol):
        path=weight_path(out,name,c)
        store_once(out/"problems"/(name+".json"),json_bytes(dict(interface=a,kappa=k,load=source)))
        model,trace=fit(a,k,source,c)
        store_once(path,weight_bytes(model))
        store_once(out/"training"/path.name,json_bytes(trace))


def measure_training(case,c,out):
    name,a,k,source=case
    start=perf_counter()
    model,trace=fit(a,k,source,c)
    temp=out/"fresh.json"
    temp.write_bytes(weight_bytes(model))
    seconds=perf_counter()-start
    p=weight_path(out,name,c)
    if temp.read_bytes()!=p.read_bytes() or json_bytes(trace)!=(out/"training"/p.name).read_bytes():
        raise RuntimeError("Fresh fitting failed to reproduce "+p.name)
    return seconds


def scalar_metrics(record):
    return {k:v for k,v in record.items() if
            isinstance(v,(int,float,str,F,bool)) or v is None or k in ("degrees","local_gaps")}


def request(case,c,route,out,protocol,state=None,*,target=None):
    name,_,_,_=case
    primary=F(protocol["tolerance"])**2
    threshold=primary if target is None else F(target)
    start=perf_counter()
    problem=json.loads((out/"problems"/(name+".json")).read_bytes())
    a,k,source=(problem[key] for key in ("interface","kappa","load"))
    shared={} if state is None else state
    previous=shared.get("delivered",{}).get(name)
    if previous and route!="assess" and target is None:
        # Return the already materialized conforming field, even when it came from
        # a previous network rather than from an FEM solve. Same policy on all routes.
        if previous["payload"] is None:
            raise RuntimeError("Cached delivery is missing the actual field")
        return dict(case=name,coordinate=c,route=route,seconds=perf_counter()-start,
                    delivered=True,reused_field=True,fallback=False,target_sq=threshold,
                    returned_id=previous["id"],returned_upper_sq=previous["upper_sq"])
    net=fem=None
    if route in ("new","legacy","assess"):
        path=weight_path(out,name,c)
        engine="legacy" if route=="legacy" else "adaptive"
        opts=protocol["legacy_options" if engine=="legacy" else "network_options"]
        net=certify_file(path,tolerance=F(protocol["tolerance"]),cache=shared,engine=engine,**opts)
        if (F(net["interface"]),F(net["kappa"]),net.get("coordinate","physical"))!=(F(a),F(k),c):
            raise ValueError("Certificate belongs to a different input")
        if net.get("load")!=source:
            raise ValueError("Certificate load differs from request")
    fallback=net is not None and net["decision"]!="certified" and route!="assess"
    if net is None or fallback:
        fem=solve_fem(a,k,threshold,load=source,state=shared.setdefault("fem",{}),return_field=True,
                      **protocol["fem"])
    payload=fem["field"] if fem else (path.read_bytes() if net["decision"]=="certified" else None)
    seconds=perf_counter()-start
    row=dict(case=name,coordinate=c,route=route,target_sq=threshold,seconds=seconds,
             fallback=fallback,reused_field=False,cert_seconds=net["seconds"] if net else 0,
             fem_seconds=fem["seconds"] if fem else 0)
    if net:
        row["net"]=scalar_metrics(net)
        if net.get("field"):
            row["net_field"]=address(out,"fields",net["field"])
        if net.get("history"):
            row["net_history"]=address(out,"histories",net["history"])
    if fem:
        row["fem"]=scalar_metrics(fem)
        row["fem_field"]=address(out,"fields",fem["field"])
        row["fem_history"]=address(out,"histories",fem["history"])
        ok=fem["decision"]=="certified"
        output_id,upper=row["fem_field"],fem["upper_sq"]
    else:
        ok=net["decision"]=="certified"
        output_id,upper=weight_path(out,name,c).relative_to(out).as_posix(),net["upper_sq"]
    row.update(delivered=ok,returned_id=output_id,returned_upper_sq=upper)
    if ok and route!="assess" and target is None:
        shared.setdefault("delivered",{})[name]=dict(id=output_id,upper_sq=upper,payload=payload)
    return row


def rotate(seq,n):
    n%=len(seq)
    return seq[n:]+seq[:n]


def cold(round_no,protocol,out):
    all_jobs=jobs(protocol)
    for i,(case,c) in enumerate(rotate(all_jobs,4*(round_no-1))):
        name=case[0]
        part=out/"cold"/f"r{round_no}_{name}_{c}.json"
        if part.exists():
            continue
        training=measure_training(case,c,out)
        rows=[]
        for route in rotate(["new","legacy","direct"],i+round_no-1):
            rows.append(request(case,c,route,out,protocol))
        for r in list(rows):
            if "net" in r and r["net"]["decision"]=="certified":
                rows.append(request(case,c,"matched_"+r["route"],out,protocol,target=r["net"]["upper_sq"]))
        atomic_write(part,json_bytes(dict(round=round_no,training_seconds=training,requests=rows)))
        n=next(r for r in rows if r["route"]=="new")
        print(f"Cold {round_no} {name} {c}: {n['net']['decision']}  "
              f"[{n['net']['D']},{n['net']['U']}], delivery {n['seconds']:.3f}s",flush=True)


def batch(round_no,protocol,out):
    for route in rotate(["new","legacy","direct","assess"],round_no-1):
        part=out/"batch"/f"r{round_no}_{route}.json"
        if part.exists():
            continue
        state={}
        rows=[request(case,c,route,out,protocol,state) for case,c in jobs(protocol)]
        atomic_write(part,json_bytes(dict(round=round_no,requests=rows)))
        print(f"Reusable {round_no} {route}: {len(rows)} requests, "
              f"{sum(r['seconds'] for r in rows):.3f}s",flush=True)
