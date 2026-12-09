"""Replay fixed-predictor assessments on the submitted weights. No reference enters a decision."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from baseline import activate
from hardware import environment

FLAT = activate()
from completion_cert import certify_file, decode, record
from completion_fem import get_witness
from completion_load import projected_modes
from completion_quadrature import Integration, hermite_rule
from phase5_data import DiffusionCase
from phase5_integral import clear_caches

TOL = Q(3, 200)
PILOT = {
    "P1": "a0_k1_constant", "P2": "a1_k2_reciprocal",
    "P3": "a0_k2_constant", "P4": "a1_k0_reciprocal",
}
TARGET = TOL**2 / 32
CAP = 2048
DEGREE_CAP = 10


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def store(path, payload):
    data = (json.dumps(payload, default=str, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def inputs():
    return {p: [FLAT / "completion/evidence/weights" / f"{key}_{c}.json"
                for c in ("physical", "resistance")] for p, key in PILOT.items()}


def reset():
    hermite_rule.cache_clear()
    clear_caches()


def precompute(a, k, load):
    n = 0 if load == "constant" else 8
    model = get_witness(a, k, load, n)
    data = model.current()
    while data["dual_energy"] - data["primal_score"] > TARGET and model.refine(DEGREE_CAP):
        data = model.current()
    return data


def fixed_result(path, bundle):
    a, k, load, net, coord, weight_hash = decode(path)
    n = bundle["load_degree"]
    case = DiffusionCase(a, k, projected_modes(a, load, n))
    start = perf_counter()
    engine = Integration(case, net, coord)
    fl, fu = engine.tighten(TARGET, CAP)
    f_seconds = perf_counter() - start
    row = record(fl, fu, bundle["primal_score"], bundle["dual_energy"],
                 bundle["oscillation"], 70, TOL)
    row.update(load_degree=n, degrees=bundle["degrees"], weights_sha256=weight_hash,
               nodes=engine.nodes, panels=len(engine.queue), f_seconds=f_seconds,
               width_goal_met=fu-fl<=TARGET,
               witness_goal_met=row["C_width"]<=TARGET)
    return row


def portable_ref(data):
    return {k:data[k] for k in ("primal_score","dual_energy","upper_sq","eta_sq",
                                 "oscillation","load_degree","degrees","field")}


def run(route, paths):
    reset()
    rows = []
    builds = []
    shared = None
    receipt_start = perf_counter()
    first_sha = digest(paths[0])
    spec = json.loads(paths[0].read_bytes())
    a,k,load = Q(spec["interface"]),Q(spec["kappa"]),spec["load"]
    for path in paths:
        begin = perf_counter()
        meta = json.loads(path.read_bytes())
        if (Q(meta["interface"]),Q(meta["kappa"]),meta["load"]) != (a,k,load):
            raise ValueError("Only predictors of one physical PDE may share fields")
        if route == "adaptive":
            reset()
            raw = certify_file(path)
            row = {key: raw[key] for key in ("weights_sha256","lower_sq","upper_sq",
                   "F_lower","F_upper","C_lower","C_upper","oscillation","D","U",
                   "decision","degrees","load_degree","nodes","panels","f_seconds","c_seconds")}
        elif route in ("fixed_cold","fixed_shared"):
            if shared is None or route == "fixed_cold":
                start = perf_counter()
                if route == "fixed_cold":
                    reset()
                shared = precompute(a,k,load)
                builds.append(dict(before_network=len(rows),seconds=perf_counter()-start,
                                   **portable_ref(shared)))
            row = fixed_result(path, shared)
        elif route in ("distance","gauss"):
            from distance import Reference
            if shared is None:
                start = perf_counter()
                shared = Reference(a,k,load,TOL)
                builds.append(dict(before_network=len(rows),seconds=perf_counter()-start,
                                   eta=str(shared.eta)))
            _,_,_,net,coord,digest_value = decode(path)
            row = (shared.assess(net,coord,TARGET,CAP,TOL) if route=="distance"
                   else shared.gauss16(net,coord,TOL))
            row["weights_sha256"] = digest_value
        else:
            raise ValueError(route)
        row["seconds"] = perf_counter() - begin
        row["weight"] = path.name
        row["prefix_seconds"] = perf_counter() - receipt_start
        rows.append(row)
    return dict(route=route, total_seconds=perf_counter()-receipt_start,
                first_weight_sha256=first_sha, rows=rows, builds=builds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=list(PILOT), choices=PILOT)
    p.add_argument("--routes", nargs="+", choices=["adaptive","fixed_cold","fixed_shared","distance","gauss"],
                   default=["adaptive","fixed_cold","fixed_shared"])
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--manifest", type=Path, help="Optional JSON mapping PDE IDs to lists of frozen weight files")
    args = p.parse_args()
    if args.rounds < 1 or len(set(args.routes))!=len(args.routes):
        p.error("Need a positive round count and unique routes")
    cases = inputs() if not args.manifest else {
        k:[(args.manifest.parent / path).resolve() for path in rows]
        for k,rows in json.loads(args.manifest.read_bytes()).items()}
    chosen = {p:cases[p] for p in args.cases}
    lock = dict(schema=1, purpose="development timings; pre-existing PDEs; no training in assessment",
                case_order=args.cases, routes=args.routes, rounds=args.rounds, tolerance=str(TOL),
                frozen_gap_target=str(TARGET), integral_target=str(TARGET), bits=70,
                maximum_panels=CAP, maximum_witness_degree=DEGREE_CAP,
                on_witness_cap="keep valid enclosure, record unmet target",
                on_undecided="retain undecided without individual enrichment in fixed-witness pilot",
                schedule="rotate routes by PDE index plus round; fixed network order",
                sources={f.name:digest(f) for f in [Path(__file__),HERE.parents[1]/"baseline.py",
                        HERE.parents[1]/"hardware.py"] + ([HERE/"distance.py"] if
                        set(args.routes)&{"distance","gauss"} else [])},
                weights={key:[dict(name=w.name,sha256=digest(w)) for w in ws] for key,ws in chosen.items()})
    path=args.out/"protocol.json"
    if path.exists():
        if json.loads(path.read_bytes())!=lock:
            raise ValueError("Different study or source in existing output directory")
    else:
        store(path,lock)
    hw=environment("A assessment",precision="70 binary fractional bits; exact rational endpoints")
    for round_i in range(args.rounds):
        for i,(key,paths) in enumerate(chosen.items()):
            j=(i+round_i)%len(args.routes)
            for route in args.routes[j:]+args.routes[:j]:
                output=args.out/f"r{round_i+1}_{key}_{route}.json"
                if output.exists():
                    receipt=json.loads(output.read_bytes())
                    if receipt["protocol_sha256"] != digest(path):
                        raise ValueError("Receipt from another protocol")
                    continue
                data=run(route,paths)
                data.update(environment=hw,round=round_i+1,case=key,protocol_sha256=digest(path))
                store(output,data)
                print(key,route,round(data["total_seconds"],3),
                      [r.get("decision") for r in data["rows"]],flush=True)


if __name__=="__main__":
    main()
