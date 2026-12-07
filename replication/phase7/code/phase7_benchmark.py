"""Cold, paired workflows. Independent reference computations live outside this module."""

import csv
from fractions import Fraction as F
import gc
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from phase5_certify import certify_file
from phase7_fem import solve_fem
from phase7_train import train_case, weight_bytes


HERE = Path(__file__).resolve().parent
ROOT = HERE/"phase7"


def json_bytes(data):
    return (json.dumps(data,default=str,sort_keys=True,indent=2)+"\n").encode()


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Different deterministic output for {path.name}")
    else:
        path.write_bytes(data)


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def initial_weights(cases,out):
    """Create the 'already trained' artifacts, independently of any timing trial."""
    for name,a,k in cases:
        network,trace,_ = train_case(a,k)
        save(out/"weights"/f"{name}.json",weight_bytes(network))
        save(out/"training"/f"{name}.json",json_bytes(trace))


def execute(name,a,k,route,round_no,target_sq,protocol,out,temp):
    weights = out/"weights"/f"{name}.json"
    training = net = fem = trace = None
    fallback = False
    gc.collect()
    start = perf_counter()
    if route in ("frozen","fresh"):
        if route=="fresh":
            network,trace,training = train_case(a,k)
            weights = temp/f"{name}.json"
            weights.write_bytes(weight_bytes(network))
        net = certify_file(weights,tolerance=F(protocol["absolute_tolerance"]),**protocol["network"])
        fallback = net["decision"]!="certified"
    if net is None or fallback:
        fem = solve_fem(a,k,target_sq,return_field=True,**protocol["fem"])
    duration = perf_counter()-start

    row = dict(case=name,interface=a,kappa=k,round=round_no,route=route,target_sq=target_sq,
               seconds=duration,training_seconds=training["training_seconds"] if training else 0,
               cert_seconds=net["seconds"] if net else 0,fem_seconds=fem["seconds"] if fem else 0,
               used_fallback=fallback,net_decision=net["decision"] if net else "",
               delivered=fem["decision"]=="certified" if fem else net["decision"]=="certified")
    if trace is not None:
        if json_bytes(trace)!=(out/"training"/f"{name}.json").read_bytes():
            raise ValueError(f"Cold retraining changed the trace for {name}")
        row.update(training)
    if net is not None:
        assert net["interface"]==F(a) and net["kappa"]==F(k)
        assert net["weights_sha256"]==sha256((out/"weights"/f"{name}.json").read_bytes()).hexdigest()
        for key in ("D","U","lower_sq","raw_lower_sq","upper_sq","F_lower","F_upper","F_width",
                    "C_lower","C_upper","C_width","nodes","panels","f_target_met","stop_reason",
                    "truncation_radius","quadrature_width","primal_dofs","flux_dofs","weights_sha256",
                    "f_seconds","c_seconds","mesh_seconds","quadrature_seconds"):
            row[key] = net[key]
        row["C_route"] = net["route"]
    if fem is not None:
        tag = "matched" if route=="matched" else "primary"
        row.update(fem_decision=fem["decision"],fem_upper_sq=fem["upper_sq"],fem_U=fem["U"],
                   fem_primal_dofs=fem["primal_dofs"],fem_flux_dofs=fem["flux_dofs"],
                   fem_cells=fem["cells"],fem_primal_score=fem["primal_score"],
                   fem_dual_energy=fem["dual_energy"],fem_levels=fem["levels"])
        assert fem["upper_sq"]==fem["dual_energy"]-fem["primal_score"]
        assert (fem["upper_sq"]<=target_sq)==row["delivered"]
        payload = json_bytes(dict(case=name,interface=a,kappa=k,load=protocol["load"],
                                  target_sq=target_sq,upper_sq=fem["upper_sq"],field=fem["field"]))
        row["field_sha256"] = sha256(payload).hexdigest()
        save(out/"fields"/f"{name}_{tag}.json",payload)
        levels = [{key:value for key,value in step.items() if not
                   (key.endswith("seconds") or key.endswith("_sec"))} for step in fem["history"]]
        save(out/"history"/f"{name}_{tag}.json",json_bytes(levels))
    return row


def benchmark(protocol,out):
    cases = protocol["cases"]
    routes = ("frozen","fem","fresh")
    absolute_sq = F(protocol["absolute_tolerance"])**2
    initial_weights(cases,out)
    rows = []
    with TemporaryDirectory() as work:
        temp = Path(work)
        for r in range(protocol["rounds"]):
            for idx in range(len(cases)):
                name,a,k = cases[(idx+2*r)%len(cases)]
                block = {}
                for j in range(len(routes)):
                    route = routes[(j+idx+r)%len(routes)]
                    row = execute(name,a,k,route,r+1,absolute_sq,protocol,out,temp)
                    block[route] = row
                    rows.append(row)
                assert block["frozen"]["net_decision"]==block["fresh"]["net_decision"]
                if block["frozen"]["net_decision"]=="certified":
                    rows.append(execute(name,a,k,"matched",r+1,block["frozen"]["upper_sq"],
                                        protocol,out,temp))
                print(f"round {r+1} {name:12} {block['frozen']['net_decision']:16} "
                      f"D={block['frozen']['D']} U={block['frozen']['U']} "
                      f"frozen delivery={block['frozen']['seconds']:.3f}s "
                      f"fresh={block['fresh']['seconds']:.3f}s FEM={block['fem']['seconds']:.3f}s",flush=True)
    write_rows(out/"runs.csv",rows)
    return rows
