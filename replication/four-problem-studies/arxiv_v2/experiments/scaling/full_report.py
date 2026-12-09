"""Collect or verify the complete 228-job C study, its 456 trials and H1--H4 diagnostics."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from full_certify import (CONFIG, HERE, RULE, activate, describe, environment, inputs,
                          protocol_key, summarize, write_atomic)
from interpret import interpret
from train import PROTOCOL as TRAIN_PROTOCOL, configurations, name


def require(condition,message):
    if not condition:
        raise ValueError(message)


def full_names():
    jobs=configurations(True)
    names={name(j):j for j in jobs}
    require(len(jobs)==len(names)==228,"Full grid must contain 228 unique configurations")
    return names


def training_device(h):
    value=h["device_used"]
    family,sep,slot=value.partition(":")
    valid=(value=="cpu" or (family=="cuda" and (not sep or (slot.isascii() and slot.isdigit()))))
    selected=h["torch_runtime"].get("selected_gpu")
    require(valid and (family=="cuda")==bool(selected),"Unrecognized or unverified training device")
    return family


def check_complete(found,expected):
    missing=set(expected)-set(found)
    extra=set(found)-set(expected)
    if missing or extra:
        raise ValueError(f"Incomplete or unrecognized full grid: {len(found)}/228; "
                         f"missing {len(missing)} ({', '.join(sorted(missing)[:3])}); "
                         f"extra {len(extra)} ({', '.join(sorted(extra)[:3])})")


def check_receipt(r,method,meta,key,*,seconds=120,cells=16384):
    require((r["method"],r["protocol_key"],r["max_seconds"],r["max_cells"])==
            (method,key,seconds,cells),"Wrong method, code or budget")
    t=r["trace"]
    require(r["field"]["sha256"]==t["weights_sha256"]==meta["sha256"],"Wrong frozen weights")
    require(r["field"]["parameters"]==meta["parameters"] and r["field"]["hidden_widths"]==meta["hidden_widths"],
            "Wrong architecture")
    require(r["hardware"]["device_used"]=="cpu" and t["bits"]==RULE["bits"],
            "Unexpected verification hardware or precision")
    require(0<=t["work"]["seconds"]<=r["process_elapsed_seconds"] and
            2<=t["terminal"]["cells"]<=t["work"]["cells"]<=cells,"Invalid counters")
    if method=="widths":
        require(len(t["checkpoints"])==len(RULE["widths"]),"Missing width checkpoint")
        for q,target in zip(t["checkpoints"],RULE["widths"],strict=True):
            width=F(q["upper"])-F(q["lower"])
            require(F(q["target"])==F(target) and width==F(q["width"])>=0 and
                    q["hit"]==(width<=F(target)),"Inconsistent width checkpoint")
    else:
        lo,hi=F(t["certificate"]["lower_sq"]),F(t["certificate"]["upper_sq"])
        require(0<=lo<=hi,"Invalid physical squared interval")
        eps=F(RULE["tolerance"])
        decision=("certified" if hi<=eps**2 and hi<=RULE["ratio"]**2*lo else
                  "above_tolerance" if lo>eps**2 else "undecided")
        require(t["certificate"]["decision"]==decision,"Inconsistent physical decision")


def collect_inputs(root,receipts):
    from types import SimpleNamespace
    paths=inputs(SimpleNamespace(weight=None,weights=root))
    jobs=full_names()
    check_complete(paths,jobs)
    for method in RULE["methods"]:
        check_complete({p.parent.name for p in receipts.glob("*/"+method+".json")},jobs)
    width_records=[]
    training={}
    key=protocol_key()
    training_key=sha256(TRAIN_PROTOCOL.read_bytes()).hexdigest()
    for id,path in sorted(paths.items()):
        mf=json.loads((path.parent/"manifest.json").read_text(encoding="utf-8"))
        require(mf["protocol_sha256"]==training_key,"Training protocol fingerprint mismatch")
        rec,=[r for r in mf["records"] if r["file"]==path.name]
        job=jobs[id]
        _,meta=describe(path)
        a,k,l=CONFIG["problems"][job["problem"]]
        require((F(meta["interface"]),F(meta["kappa"]),meta["load"],meta["coordinate"])==
                (F(a),F(k),l,job["coordinate"]),"Frozen weights specify a different PDE")
        require(meta["hidden_widths"]==[job["width"]]*job["depth"] and
                meta["parameters"]==rec["parameters"] and meta["sha256"]==rec["sha256"],
                "Frozen metadata disagree with the training manifest")
        h=rec["hardware"]
        require(h["precision"]=="float64" and h["seed"]==job["seed"],"Missing training provenance")
        training[id]=dict(device=training_device(h),device_used=h["device_used"],seconds=rec["training_seconds"],
                          cpu_model=h["cpu"]["model"],gpu_model=h["torch_runtime"].get("selected_gpu"),
                          final_F=rec["final_F"],product_spectral_norms=rec["product_spectral_norms"])
        for method in RULE["methods"]:
            r=json.loads((receipts/id/(method+".json")).read_text(encoding="utf-8"))
            check_receipt(r,method,meta,key)
            if method=="widths":
                width_records.append((job,r))
    return paths,training,width_records


def gauss_functional(data):
    """Unvalidated physical F, using 16 Gauss points per axis on each material."""
    import numpy as np
    s,w=np.polynomial.legendre.leggauss(16)
    s,w=(s+1)/2,w/2
    alpha,kappa=float(F(data["interface"])),float(F(data["kappa"]))
    R=alpha+(1-alpha)/kappa
    net=data.get("network",data)
    if net["architecture"]=="dense_tanh2":
        layers=[(net["W1"],net["b1"]),(net["W2"],net["b2"])]
        out,bias=net["w3"],net["b3"]
    else:
        require(net["architecture"]=="dense_tanh_layers","Unknown floating quadrature architecture")
        layers=[(h["weight"],h["bias"]) for h in net["hidden"]]
        out,bias=net["output_weight"],net["output_bias"]
    float_array=np.vectorize(lambda value:float(F(value)),otypes=[float])
    layers=[(float_array(matrix).T,float_array(bvec)) for matrix,bvec in layers]
    out,bias=float_array(out),float(F(bias))
    total=0.
    for left,right,a in [(0.,alpha,1.),(alpha,1.,kappa)]:
        x,y=np.meshgrid(left+(right-left)*s,s,indexing="ij")
        x,y=x.ravel(),y.ravel()
        if data["coordinate"]=="resistance":
            t=left/R+(x-left)/(a*R)
            slope=1/(a*R)
        else:
            require(data["coordinate"]=="physical","Unknown neural coordinate")
            t,slope=x,1.
        hidden=np.stack((t,y),axis=1)
        dt=np.broadcast_to([1.,0.],hidden.shape)
        dy=np.broadcast_to([0.,1.],hidden.shape)
        for matrix,bvec in layers:
            hidden=np.tanh(hidden @ matrix+bvec)
            deriv=1-hidden*hidden
            dt,dy=(dt @ matrix)*deriv,(dy @ matrix)*deriv
        N,nt,ny=hidden @ out+bias,dt @ out,dy @ out
        bt,by=t*(1-t),y*(1-y)
        v=bt*by*N
        vx=slope*by*((1-2*t)*N+bt*nt)
        vy=bt*((1-2*y)*N+by*ny)
        require(data["load"] in ("constant","reciprocal"),"Unknown physical load")
        f=1. if data["load"]=="constant" else 1/(1+x+y)
        total+=(right-left)*np.outer(w,w).ravel() @ (a*(vx*vx+vy*vy)-2*f*v)
    require(math.isfinite(total),"Nonfinite binary64 fixed Gauss result")
    return float(total)


def score_gauss(value,terminal):
    lo,hi=F(terminal["lower"]),F(terminal["upper"])
    val=F(value)
    return "below" if val<lo else "above" if val>hi else "within"


def measure_gauss(path,terminal):
    values=[]
    durations=[]
    for _ in range(3):
        start=perf_counter()
        v=gauss_functional(json.loads(path.read_bytes()))
        durations.append(perf_counter()-start)
        values.append(v)
    return dict(order_per_axis=16,material_panels=2,node_evaluations_per_repeat=512,
                estimates=values,seconds=durations,median_seconds=median(durations),
                position_vs_certified_interval=score_gauss(values[1],terminal),
                clock_scope="Unvalidated binary64 physical functional, post-decision; 3 serial runs, including reading and decoding rational weights, node construction, differentiation and summation. NumPy imported before timing; process and OS caches may be warm.")


def check_gauss(path,terminal,row):
    vals=row["estimates"]
    duration=row["seconds"]
    require((row["order_per_axis"],row["material_panels"],row["node_evaluations_per_repeat"])==(16,2,512)
            and len(vals)==len(duration)==3 and min(duration)>0 and median(duration)==row["median_seconds"],
            "Floating Gauss timing receipt is inconsistent")
    value=gauss_functional(json.loads(path.read_bytes()))
    require(all(math.isclose(value,v,rel_tol=1e-11,abs_tol=1e-13) for v in vals),
            "Unvalidated Gauss value changed beyond the diagnostic tolerance")
    require(score_gauss(vals[1],terminal)==row["position_vs_certified_interval"],
            "Floating Gauss interval comparison differs")


def inspect_model(path,data,grid,env,verify_path,terminal,checking):
    from diagnostics import one
    archive=json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.exists() else None
    if archive:
        require(archive["grid"]==grid and archive["field"]["sha256"]==data,
                f"Stale diagnostic receipt: {path.name}")
    else:
        row=one(path,grid)
        archive=dict(**row,grid=grid,hardware=env,
                     interpretation="Numerator: certified initial-panel derivative bound. Denominator: floating signed directional Taylor coefficients at sampled points.")
    if "float_gauss" not in archive:
        require(not checking,"Missing post-decision Gauss timing; collect the report first")
        archive["float_gauss"]=measure_gauss(path,terminal)
        write_atomic(verify_path,archive)
    if checking:
        check_gauss(path,terminal,archive["float_gauss"])
    return archive


def replay_diagnostic(path,row,grid):
    from diagnostics import one
    result=one(path,grid,record_units=False)
    require(result["field"]["sha256"]==row["field"]["sha256"] and row["grid"]==grid,"Diagnostic weight/grid differs")
    for a,b in zip(result["directions"],row["directions"],strict=True):
        require((a["material"],a["axis"],F(a["rigorous_derivative_div_factorial_upper"]))==
                (b["material"],b["axis"],F(b["rigorous_derivative_div_factorial_upper"])),
                "Order-12 rigorous derivative coefficient differs")
        if a["sampled_max"] is None or b["sampled_max"] is None:
            require(a["sampled_max"] is b["sampled_max"],"Diagnostic availability differs")
        else:
            require(math.isclose(a["sampled_max"],b["sampled_max"],rel_tol=1e-8,abs_tol=1e-12),
                    "Sampled float64 derivative estimate differs")
        if a["upper_over_sampled"] is None or b["upper_over_sampled"] is None:
            require(a["upper_over_sampled"] is b["upper_over_sampled"],"Quotient availability differs")
        else:
            require(math.isclose(a["upper_over_sampled"],b["upper_over_sampled"],rel_tol=1e-8,abs_tol=1e-12),
                    "Diagnostic bound-to-sample ratio differs")


def report(args):
    from diagnostics import check_signed_jets
    paths,training,width_records=collect_inputs(args.weights,args.receipts)
    check_signed_jets()
    associations=interpret(width_records)
    require(len(associations["matched_regularization"])==60,"Missing like-for-like regularized pairs")
    measurements=defaultdict(list)
    devices=Counter()
    for meta in training.values():
        devices[(meta["device"],meta["gpu_model"] or meta["cpu_model"])]+=1
    env=environment("C H1/H4 unit costs and derivative diagnostics","cpu",precision="binary64 samples; 70-bit verified bound")
    terminals={name(j):receipt["trace"]["terminal"] for j,receipt in width_records}
    gauss_records={}
    for id,path in sorted(paths.items()):
        diag_file=args.output/"per_weight"/(id+".json")
        if args.check and not diag_file.exists():
            raise FileNotFoundError(diag_file)
        row=inspect_model(path,sha256(path.read_bytes()).hexdigest(),args.grid,env,diag_file,terminals[id],args.check)
        gauss_records[id]=dict(position=row["float_gauss"]["position_vs_certified_interval"],
                               median_seconds=row["float_gauss"]["median_seconds"])
        if args.check:
            replay_diagnostic(path,row,args.grid)
        cost=row["unit_costs"]
        require((cost["rectangles"],cost["nodes"])==(4,144) and
                min(cost["panels_seconds"],cost["boxes_seconds"])>0,"Invalid diagnostic cost receipt")
        ratios=[d["upper_over_sampled"] for d in row["directions"] if d["upper_over_sampled"] is not None]
        measurements["x".join(map(str,row["field"]["hidden_widths"]))].append((
            cost["boxes_seconds"]/cost["rectangles"],cost["panels_seconds"]/cost["nodes"],*ratios))
    groups={}
    for shape,observations in sorted(measurements.items()):
        ratios=[r for row in observations for r in row[2:]]
        groups[shape]=dict(inputs=len(observations),median_seconds_per_box=median(v[0] for v in observations),
             median_panel_seconds_per_node=median(v[1] for v in observations),
             finite_diagnostic_ratios=len(ratios),median_upper_over_sampled=median(ratios) if ratios else None)
    summary=dict(training_protocol_sha256=sha256(TRAIN_PROTOCOL.read_bytes()).hexdigest(),
                 certification_protocol_key=protocol_key(),training_hardware=[
                     dict(device=k[0],model=k[1],jobs=n) for k,n in sorted(devices.items())],
                 training=training,full_certification=summarize(paths,args.receipts),
                 diagnostic_points_per_material=args.grid**2,unit_costs_and_directional_ratios=groups,
                 float_gauss=dict(inputs=len(gauss_records),median_per_job_seconds=median(
                     r["median_seconds"] for r in gauss_records.values()),
                     positions=dict(Counter(r["position"] for r in gauss_records.values())),per_weight=gauss_records),
                 **associations)
    target=args.output/"full_report.json"
    if args.check:
        require(summary==json.loads(target.read_text(encoding="utf-8")),"Full report differs from source records")
    else:
        write_atomic(target,summary)
    print("Verified 228 training jobs, 456 cold trials, 60 matched regularization pairs, and 228 diagnostic files.")


def gate_regression():
    # The smoke records use short budgets: use them for end-to-end validation,
    # check separately that the full-grid gate rejects them.
    names=full_names()
    check_complete(names,names)
    for bad in [list(names)[:-1],set(names)|{"unexpected"}]:
        try:
            check_complete(bad,names)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete or expanded grid passed")
    for slot in ("cuda","cuda:0","cuda:1"):
        assert training_device(dict(device_used=slot,torch_runtime={"selected_gpu":"T4"}))=="cuda"
    assert training_device(dict(device_used="cpu",torch_runtime={}))=="cpu"
    for slot,gpu in [("cuda:0",None),("cuda:", "T4"),("cpu","T4"),("cuda:-1","T4")]:
        try:
            training_device(dict(device_used=slot,torch_runtime={"selected_gpu":gpu}))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid or unverified accelerator slot accepted")
    examples=sorted((HERE/"full_smoke").glob("*/*.json"))
    require(len(examples)==6,"Run smoke_full.py first")
    for path in examples:
        r=json.loads(path.read_text(encoding="utf-8"))
        check_receipt(r,r["method"],r["field"],protocol_key(),seconds=15,cells=2048)
        for changed,meta in ((r,r["field"]), (dict(r,max_seconds=120,max_cells=16384),
                                                dict(r["field"],sha256="0"*64))):
            try:
                check_receipt(changed,r["method"],meta,protocol_key())
            except ValueError:
                pass
            else:
                raise AssertionError("Short-budget or mismatched-weight trial passed full gate")
    print("Full-C roster, cold-budget, endpoint and hash gate regressions passed.")


def gauss_pilot(args):
    import numpy
    root=activate()
    manufactured=dict(interface="1/3",kappa="1",load="constant",coordinate="physical",network=dict(
        architecture="dense_tanh2",W1=[[0,0]],b1=[0],W2=[[0]],b2=[0],w3=[0],b3=1))
    require(abs(gauss_functional(manufactured)-float(-F(1,30)))<1e-14,
            "Manufactured bubble disagrees with its exact integrated physical functional")
    paths=[HERE/"weights"/"P1_resistance_d2_m4_seed0_p0.json",
           HERE/"cpu_probe"/"P1_resistance_d3_m16_seed0_p0.json",
           root/"completion"/"evidence"/"weights"/"a1_k2_reciprocal_resistance.json"]
    target=args.output or HERE/"pilot"/"float_gauss.json"
    if args.check:
        archive=json.loads(target.read_text(encoding="utf-8"))
        require(len(archive["records"])==len(paths),"Floating Gauss pilot row count differs")
    else:
        archive=dict(hardware=environment("C post-decision floating Gauss pilot","cpu",precision="binary64"),
                     numpy=numpy.__version__,pde_exact_manufactured_F="-1/30",records=[])
    for i,path in enumerate(paths):
        digest=sha256(path.read_bytes()).hexdigest()
        strict=json.loads((HERE/"full_smoke"/path.stem/"widths.json").read_text(encoding="utf-8"))
        terminal=strict["trace"]["terminal"]
        require(strict["field"]["sha256"]==digest,"Different frozen weights in Gauss pilot")
        if args.check:
            entry=archive["records"][i]
            require((entry["file"],entry["sha256"])==(path.name,digest),"Pilot input mismatch")
        else:
            entry=dict(file=path.name,sha256=digest,float_gauss=measure_gauss(path,terminal))
            archive["records"].append(entry)
        check_gauss(path,terminal,entry["float_gauss"])
    if not args.check:
        write_atomic(target,archive)
    print("Verified manufactured polynomial and three materialwise floating Gauss pilot results.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--receipts",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--grid",type=int,default=17)
    p.add_argument("--test-gates",action="store_true")
    p.add_argument("--gauss-pilot",action="store_true")
    args=p.parse_args()
    if args.test_gates:
        gate_regression()
        return
    if args.gauss_pilot:
        gauss_pilot(args)
        return
    if not all([args.weights,args.receipts,args.output]) or args.grid<2:
        p.error("--weights --receipts and --output are required; --grid>=2")
    activate()
    report(args)


if __name__=="__main__":
    main()
