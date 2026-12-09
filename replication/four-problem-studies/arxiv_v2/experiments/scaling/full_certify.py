"""Time, resume, and replay independent integral-width and absolute-error certifications."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from heapq import heappop
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

from train import CONFIG, HERE, configurations, name
from baseline import activate
from hardware import environment


PROTOCOL = HERE/"full_certification_protocol.json"
RULE = json.loads(PROTOCOL.read_text(encoding="utf-8"))
EPS = F(RULE["tolerance"])


def protocol_key():
    digest = sha256()
    for file in (PROTOCOL, Path(__file__), HERE/"deep_verified.py", HERE.parents[1]/"baseline.py"):
        digest.update(file.name.encode()+b"\0"+file.read_text(encoding="utf-8").encode()+b"\0")
    return digest.hexdigest()


def write_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",newline="\n",dir=path.parent,
                                     delete=False,suffix=".partial") as out:
        tmp = Path(out.name)
        try:
            json.dump(obj,out,indent=2,allow_nan=False)
            out.write("\n")
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def describe(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    net = data.get("network",data)
    if net["architecture"] == "dense_tanh2":
        layers = [(net["W1"],net["b1"]),(net["W2"],net["b2"])]
        readout = net["w3"]
    elif net["architecture"] == "dense_tanh_layers":
        layers = [(h["weight"],h["bias"]) for h in net["hidden"]]
        readout = net["output_weight"]
    else:
        raise ValueError("Unknown network architecture")
    dims = [len(b) for _,b in layers]
    params = sum(sum(len(row) for row in weights)+len(bias) for weights,bias in layers)+len(readout)+1
    steep = max(math.hypot(*[float(F(w)) for w in row]) for row in layers[0][0])
    payload = data if "network" in data else dict(data, network=net)
    return payload, dict(sha256=sha256(raw).hexdigest(),name=path.name,
                      interface=data["interface"],kappa=data["kappa"],load=data["load"],
                      coordinate=data["coordinate"],architecture=net["architecture"],
                      hidden_widths=dims,parameters=params,max_first_row_l2_diagnostic=steep)


def engine_for(data):
    from deep_verified import integrate_file
    from ours import run
    return run if data["network"]["architecture"] == "dense_tanh2" else integrate_file


def new_integral(data):
    from completion_load import projected_modes
    from completion_quadrature import Integration, hermite_rule
    from deep_verified import DeepIntegral
    from ours import ReciprocalIntegration
    from phase5_data import DiffusionCase
    from phase5_integral import clear_caches
    hermite_rule.cache_clear()
    clear_caches()
    alpha, kappa = F(data["interface"]), F(data["kappa"])
    case = DiffusionCase(alpha,kappa,projected_modes(alpha,"constant"))
    net, coord, load = data["network"], data["coordinate"], data["load"]
    kwargs = dict(bits=RULE["bits"],n=RULE["gauss_nodes"])
    if net["architecture"] == "dense_tanh2":
        cls = Integration if load == "constant" else ReciprocalIntegration
        return cls(case,net,coord,**kwargs)
    return DeepIntegral(case,net,coord,load,**kwargs)


def physical_witness(w):
    from completion_cert import norm_interval
    s = w.current()
    p, j, d = s["primal_score"],s["dual_energy"],s["oscillation"]
    if j-p != sum(s["local_gaps"]):
        raise ArithmeticError("Projected witness gap fails the equilibrium identity")
    # The physical and projected solution norms differ by at most d.
    # norm_interval with the zero predictor bounds the physical compliance.
    lo,hi = norm_interval(F(0),F(0),p,j,d,RULE["bits"])
    out = dict(primal=str(p),dual=str(j),oscillation=str(d),degrees=list(s["degrees"]),
               load_degree=w.load_degree,steps=w.steps,lower=str(lo),upper=str(hi))
    return out


def endpoints(pair,w):
    from completion_cert import record
    r = record(*pair,F(w["lower"]),F(w["upper"]),F(0),RULE["bits"],EPS)
    return {k:str(r[k]) for k in ("lower_sq","upper_sq","D","U","decision","F_width","C_width")}


def frontier(engine):
    return dict(cells=len(engine.queue),point_evaluations=engine.nodes,
                box_evaluations=engine.mesh_visits,quadrature_panels=engine.quad_panels)


def absolute(path,cap,seconds):
    from completion_fem import get_witness
    from ours import integral_on_mesh
    from phase6_integral import children
    start = perf_counter()
    deadline = start+seconds
    data, field = describe(path)
    if data["load"] not in ("constant","reciprocal") or data["coordinate"] not in ("physical","resistance"):
        raise ValueError("Unsupported PDE")
    state = {}
    def get(n):
        return get_witness(F(data["interface"]),F(data["kappa"]),data["load"],n,
                           state=state,bits=RULE["witness_coefficient_bits"])

    s0=perf_counter()
    eng = new_integral(data)
    pair=integral_on_mesh(eng,float("inf"))
    phase={"integral":perf_counter()-s0,"witness":0.}
    completed=frontier(eng)
    s0=perf_counter()
    w=get(RULE["load_initial_degree"])
    scores=physical_witness(w)
    phase["witness"]+=perf_counter()-s0
    history=[]
    reason="decision"
    while True:
        r=endpoints(pair,scores)
        history.append(dict(elapsed_seconds=perf_counter()-start,complete_cells=completed["cells"],
                            load_degree=w.load_degree,degrees=list(w.degrees),decision=r["decision"],
                            F_width=r["F_width"],C_width=r["C_width"]))
        if r["decision"] != "undecided":
            break
        if perf_counter() >= deadline:
            reason="time_budget"
            break
        options=[]
        if len(eng.queue)<cap and pair[1]>pair[0]:
            options.append((pair[1]-pair[0],"integral"))
        raw = F(scores["dual"])-F(scores["primal"])
        if min(w.degrees)<RULE["witness_max_degree"]:
            options.append((raw,"witness"))
        if data["load"]=="reciprocal" and w.load_degree<RULE["load_max_degree"]:
            options.append((max(F(0),F(r["C_width"])-raw),"data"))
        if not options:
            reason="resource_caps"
            break
        _,action=max(options,key=lambda x:x[0])
        history[-1]["next"]=action
        if action=="integral":
            s0=perf_counter()
            target=(pair[1]-pair[0])/4
            while len(eng.queue)<cap and perf_counter()<deadline:
                neg,side,rect,axis=heappop(eng.queue)
                eng.radius+=neg
                eng.measured.pop((side,rect),None)
                for child in children(rect,axis):
                    eng.insert(child,side)
                if 2*eng.radius<=target:
                    break
            updated=integral_on_mesh(eng,deadline)
            phase["integral"]+=perf_counter()-s0
            if updated is None:
                reason="time_budget"
                break
            pair=updated
            completed=frontier(eng)
        else:
            s0=perf_counter()
            if action=="witness":
                if not w.refine(RULE["witness_max_degree"]):
                    raise ArithmeticError("Selected witness refinement was unavailable")
            else:
                w=get(min(w.load_degree+2,RULE["load_max_degree"]))
            scores=physical_witness(w)
            phase["witness"]+=perf_counter()-s0
    return dict(weights_sha256=field["sha256"],bits=RULE["bits"],terminal=dict(
                lower=str(pair[0]),upper=str(pair[1]),width=str(pair[1]-pair[0]),**completed),
                witness=scores,certificate=endpoints(pair,scores),history=history,stop_reason=reason,
                phases_seconds=phase,work=dict(**frontier(eng),seconds=perf_counter()-start))


def run_one(path,method,cap,seconds):
    hardware=environment("C "+method+" verification","cpu",precision="70 fractional bits")
    data,meta=describe(path)
    if method=="widths":
        trace=engine_for(data)(path,RULE["widths"],cap,seconds)
    else:
        trace=absolute(path,cap,seconds)
    return dict(method=method,max_seconds=seconds,max_cells=cap,protocol_key=protocol_key(),
                field=meta,hardware=hardware,trace=trace)


def recheck(path,r):
    from completion_fem import get_witness
    data,meta=describe(path)
    assert all(r["field"][k]==v for k,v in meta.items() if k!="max_first_row_l2_diagnostic")
    assert math.isclose(r["field"]["max_first_row_l2_diagnostic"],meta["max_first_row_l2_diagnostic"],rel_tol=1e-14)
    assert r["trace"]["weights_sha256"]==meta["sha256"]
    assert r["protocol_key"]==protocol_key()
    trace=r["trace"]
    if r["method"]=="widths":
        for cp,target in zip(trace["checkpoints"],RULE["widths"],strict=True):
            assert F(cp["target"])==F(target) and cp["hit"]==(F(cp["width"])<=F(target))
        marks=[*trace["checkpoints"],trace["terminal"]]
    else:
        scores=trace["witness"]
        w=get_witness(F(meta["interface"]),F(meta["kappa"]),meta["load"],scores["load_degree"],
                      bits=RULE["witness_coefficient_bits"])
        for _ in range(scores["steps"]):
            assert w.refine(RULE["witness_max_degree"])
        assert scores==physical_witness(w)
        t=trace["terminal"]
        assert trace["certificate"]==endpoints((F(t["lower"]),F(t["upper"])),scores)
        assert trace["stop_reason"]!="decision" or trace["certificate"]["decision"]!="undecided"
        marks=[t]
    meshes={}
    for t in marks:
        pair=F(t["lower"]),F(t["upper"])
        assert F(t["width"])==pair[1]-pair[0]>=0
        assert meshes.setdefault(t["cells"],pair)==pair
    from ours import integral_on_mesh
    from phase6_integral import children
    eng=new_integral(data)
    for cells,pair in sorted(meshes.items()):
        while len(eng.queue)<cells:
            neg,side,rect,axis=heappop(eng.queue)
            eng.radius+=neg
            eng.measured.pop((side,rect),None)
            for child in children(rect,axis):
                eng.insert(child,side)
        assert len(eng.queue)==cells and integral_on_mesh(eng,float("inf"))==pair


def inputs(args):
    if args.weight:
        paths={p.stem:p for p in args.weight}
        if len(paths)!=len(args.weight):
            raise ValueError("Duplicate explicit weight name")
        return paths
    if not args.weights:
        raise ValueError("Supply --weights manifest root or --weight files")
    jobs={name(j):j for j in configurations(True)}
    paths={}
    for mf in sorted(args.weights.rglob("manifest.json")):
        spec=json.loads(mf.read_text(encoding="utf-8"))
        if spec.get("mode")!="full_proposed":
            continue
        for r in spec["records"]:
            job=name(r["job"])
            path=mf.parent/r["file"]
            if job not in jobs or r["job"]!=jobs[job] or path.stem!=job:
                raise ValueError(f"Unexpected full job {job}")
            if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
                raise ArithmeticError(f"Hash mismatch on {path}")
            if job in paths:
                raise ValueError(f"Duplicate manifest record {job}")
            paths[job]=path
    if not paths:
        raise ValueError("No full training manifests found")
    return paths


def summarize(paths,out):
    by_shape={}
    total=Counter()
    for job in paths:
        for method in RULE["methods"]:
            path=out/job/(method+".json")
            if not path.is_file():
                total["missing_"+method]+=1
                continue
            r=json.loads(path.read_text(encoding="utf-8"))
            assert r["protocol_key"]==protocol_key() and r["method"]==method
            t=r["trace"]
            key="x".join(map(str,r["field"]["hidden_widths"]))
            group=by_shape.setdefault(key,dict(widths=[],absolute=[]))
            group[method].append(r)
            total[method]+=1
    table={}
    for key,g in by_shape.items():
        rows=g["widths"]
        hits=[sum(r["trace"]["checkpoints"][k]["hit"] for r in rows) for k in range(len(RULE["widths"]))]
        statuses=Counter(r["trace"]["certificate"]["decision"] for r in g["absolute"])
        table[key]=dict(width_trials=len(rows),hits=hits,absolute_trials=len(g["absolute"]),decisions=dict(statuses),
                        median_widths_wall_seconds=statistics.median([r["trace"]["work"]["seconds"] for r in rows]) if rows else None)
    return dict(requested_weights=len(paths),expected_full_jobs=len(configurations(True)),counts=dict(total),
                targets=RULE["widths"],groups=table)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,help="Root recursively containing full-job manifests")
    p.add_argument("--weight",type=Path,nargs="+",help="Explicit frozen files for a pilot")
    p.add_argument("--receipts",type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    for mode in ("run","replay","summary"):
        g.add_argument("--"+mode,action="store_true")
    g.add_argument("--worker",choices=RULE["methods"],help=argparse.SUPPRESS)
    p.add_argument("--seconds",type=float,default=RULE["per_method_seconds"])
    p.add_argument("--cells",type=int,default=RULE["per_method_cells"])
    args=p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0 or args.cells<2:
        p.error("--seconds must be positive and finite; --cells must be at least 2")
    if args.worker:
        activate()
        write_atomic(args.receipts,run_one(args.weight[0],args.worker,args.cells,args.seconds))
        return
    paths=inputs(args)
    if args.summary:
        print(json.dumps(summarize(paths,args.receipts),indent=2))
        return
    if args.replay:
        activate()
    for job,path in paths.items():
        digest=sha256(path.read_bytes()).hexdigest()
        for method in RULE["methods"]:
            dest=args.receipts/job/(method+".json")
            if dest.exists():
                r=json.loads(dest.read_text(encoding="utf-8"))
                if (r["field"]["sha256"],r["method"],r["protocol_key"],r["max_cells"],r["max_seconds"])!=(
                        digest,method,protocol_key(),args.cells,args.seconds):
                    raise ValueError(f"Stale receipt {dest}; use a separate batch directory")
                if args.replay:
                    recheck(path,r)
            elif args.replay:
                raise FileNotFoundError(dest)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                    result=Path(tmp)/"result.json"
                    start=perf_counter()
                    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--worker",method,
                                    "--weight",str(path.resolve()),"--receipts",str(result.resolve()),
                                    "--seconds",str(args.seconds),"--cells",str(args.cells)],check=True)
                    elapsed=perf_counter()-start
                    r=json.loads(result.read_text(encoding="utf-8"))
                    r["process_elapsed_seconds"]=elapsed
                    write_atomic(dest,r)
        print(("verified " if args.replay else "recorded ")+job,flush=True)
    report=summarize(paths,args.receipts)
    if args.run:
        write_atomic(args.receipts/"summary.json",report)
    print(json.dumps(report["counts"],sort_keys=True))


if __name__=="__main__":
    main()
