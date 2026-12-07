"""Cold delivery and exact paired contrasts for the four phase-eight procedures."""
from fractions import Fraction as F
from hashlib import sha256
import gc
import json
from pathlib import Path
from time import perf_counter

from phase7_benchmark import json_bytes, save, write_rows
from phase7_fem import solve_fem
from phase7_train import weight_bytes
from phase8_cert import certify_file
from phase8_train import train_case


HERE = Path(__file__).resolve().parent
ROOT = HERE / "phase8"
CERT_KEYS = ("decision", "D", "U", "lower_sq", "raw_lower_sq", "upper_sq", "F_lower",
             "F_upper", "F_width", "C_lower", "C_upper", "C_width", "panels", "nodes",
             "f_target_met", "stop_reason", "weights_sha256", "primal_dofs", "flux_dofs")


def field_record(result, case, a, k, tag, out):
    payload = json_bytes(dict(interface=a, kappa=k, case=case, target_sq=result["target_sq"],
                              upper_sq=result["upper_sq"], field=result["field"]))
    path = out / "fields" / f"{case}_{tag}.json"
    save(path, payload)
    if result["upper_sq"] != result["dual_energy"] - result["primal_score"]:
        raise ArithmeticError("Inconsistent exact finite-element certificate")
    return dict(fem_file=path.relative_to(out).as_posix(), fem_sha256=sha256(payload).hexdigest(),
                fem_target_sq=result["target_sq"], fem_upper_sq=result["upper_sq"],
                fem_U=result["U"], fem_decision=result["decision"], fem_cells=result["cells"],
                fem_primal_dofs=result["primal_dofs"], fem_flux_dofs=result["flux_dofs"],
                fem_levels=result["levels"])


def fem_request(case, a, k, target, tag, protocol, out):
    gc.collect()
    start = perf_counter()
    result = solve_fem(a, k, target, return_field=True, **protocol["fem"])
    duration = perf_counter()-start
    return dict(case=case, seconds=duration, **field_record(result, case, a, k, tag, out))


def network_request(case, a, k, coord, recipe, route, target, protocol, out):
    stem = f"{case}_{coord}_{recipe}"
    path = out / "weights" / (stem+".json")
    gc.collect()
    trace = None
    training = fallback_seconds = 0.0
    start = perf_counter()
    if route == "fresh":
        network, trace, _ = train_case(a, k, coord, recipe)
        path.write_bytes(weight_bytes(network))
        training = perf_counter()-start
    net = certify_file(path, tolerance=F(protocol["absolute_tolerance"]), **protocol["network"])
    if (net["interface"], net["kappa"], net["coordinate"]) != (F(a), F(k), coord):
        raise RuntimeError("Weights refer to another PDE or coordinate")
    fem = None
    if net["decision"] != "certified":
        begin = perf_counter()
        fem = solve_fem(a, k, target, return_field=True, **protocol["fem"])
        fallback_seconds = perf_counter()-begin
    duration = perf_counter()-start
    row = dict(case=case, interface=a, kappa=k, coordinate=coord, training=recipe, route=route,
               weight_file=path.relative_to(out).as_posix(), seconds=duration,
               training_seconds=training, cert_seconds=net["seconds"], F_seconds=net["f_seconds"],
               C_seconds=net["c_seconds"], fallback_seconds=fallback_seconds,
               **{key: net[key] for key in CERT_KEYS})
    row["delivered"] = (fem["decision"] == "certified") if fem else True
    if trace is not None:
        save(out / "training" / (stem+".json"), json_bytes(trace))
    if fem:
        row.update(field_record(fem, case, a, k, "primary", out))
    return row


def run_case(index, case_data, protocol, out):
    case,a,k = case_data
    target = F(protocol["absolute_tolerance"])**2
    arms = [(c,t) for t in protocol["training"] for c in protocol["coordinates"]]
    arms = arms[index % len(arms):] + arms[:index % len(arms)]
    rows, fem_rows = [], []
    if index % 2 == 0:
        fem_rows.append(dict(kind="direct", coordinate="", training="",
                             **fem_request(case,a,k,target,"primary",protocol,out)))
    for coord, recipe in arms:
        block = [network_request(case,a,k,coord,recipe,r,target,protocol,out)
                 for r in ("fresh","frozen")]
        if any(block[0][key] != block[1][key] for key in CERT_KEYS):
            raise RuntimeError("Frozen and fresh certificates differ")
        rows.extend(block)
        r = block[1]
        if r["decision"] == "certified":
            matched = fem_request(case,a,k,r["upper_sq"],f"{coord}_{recipe}_matched",protocol,out)
            fem_rows.append(dict(kind="matched",coordinate=coord,training=recipe,**matched))
        print(f"{case:12} {coord:10} {recipe:8} {r['decision']:16} [{r['D']},{r['U']}] "
              f"fresh={block[0]['seconds']:.2f}s frozen={r['seconds']:.2f}s",flush=True)
    if index % 2:
        fem_rows.append(dict(kind="direct", coordinate="", training="",
                             **fem_request(case,a,k,target,"primary",protocol,out)))
    return dict(requests=rows, finite_element=fem_rows)


def exact_pair(case, label, signed_rows):
    lower = sum(min(sign*F(r["F_lower"]),sign*F(r["F_upper"])) for sign,r in signed_rows)
    upper = sum(max(sign*F(r["F_lower"]),sign*F(r["F_upper"])) for sign,r in signed_rows)
    if sum(s for s,_ in signed_rows) or lower > upper:
        raise ValueError("Invalid common-compliance contrast")
    direction = "decrease" if upper < 0 else ("increase" if lower > 0 else "unresolved")
    return dict(case=case, comparison=label, delta_sq_lower=lower, delta_sq_upper=upper,
                direction=direction, minimum_proven_change=max(-upper,lower,F(0)))


def comparisons(rows, cases):
    result = []
    for case,_,_ in cases:
        cell = {(r["coordinate"],r["training"]):r for r in rows
                if r["case"] == case and r["route"] == "frozen"}
        p,r = "physical","resistance"
        l,i = "legacy","improved"
        for recipe in (l,i):
            result.append(exact_pair(case,"coordinate_"+recipe,
                                      [(1,cell[r,recipe]),(-1,cell[p,recipe])]))
        for coord in (p,r):
            result.append(exact_pair(case,"training_"+coord,[(1,cell[coord,i]),(-1,cell[coord,l])]))
        result.append(exact_pair(case,"interaction",[(1,cell[r,i]),(-1,cell[p,i]),
                                                      (-1,cell[r,l]),(1,cell[p,l])]))
    return result


def totals(rows, fem, protocol):
    direct = [r for r in fem if r["kind"] == "direct"]
    result = []
    for t in protocol["training"]:
        for c in protocol["coordinates"]:
            group = [r for r in rows if r["training"] == t and r["coordinate"] == c]
            cold = [r for r in group if r["route"] == "frozen"]
            fresh = [r for r in group if r["route"] == "fresh"]
            matched = [r for r in fem if (r["kind"],r["training"],r["coordinate"]) == ("matched",t,c)]
            ok = [r for r in cold if r["decision"] == "certified"]
            result.append(dict(training=t,coordinate=c,cases=len(cold),certified=len(ok),
                above=sum(r["decision"]=="above_tolerance" for r in cold),
                undecided=sum(r["decision"]=="undecided" for r in cold),
                frozen_delivered=sum(r["delivered"] for r in cold),fresh_delivered=sum(r["delivered"] for r in fresh),
                frozen_seconds=sum(r["seconds"] for r in cold),fresh_seconds=sum(r["seconds"] for r in fresh),
                training_seconds=sum(r["training_seconds"] for r in fresh),cert_seconds=sum(r["cert_seconds"] for r in cold),
                fallback_seconds=sum(r["fallback_seconds"] for r in cold),
                direct_seconds=sum(r["seconds"] for r in direct),matched_count=len(matched),
                matched_fem_delivered=sum(r["fem_decision"]=="certified" for r in matched),
                matched_fem_seconds=sum(r["seconds"] for r in matched),
                successful_frozen_seconds=sum(r["seconds"] for r in ok)))
    return result


def results(out, protocol):
    records = [json.loads((out/"checkpoints"/(name+".json")).read_bytes()) for name,_,_ in protocol["cases"]]
    rows = [r for block in records for r in block["requests"]]
    fem = [r for block in records for r in block["finite_element"]]
    write_rows(out/"requests.csv", rows)
    write_rows(out/"fem.csv", fem)
    write_rows(out/"paired_differences.csv", comparisons(rows,protocol["cases"]))
    write_rows(out/"batch_costs.csv", totals(rows,fem,protocol))
    return rows, fem
