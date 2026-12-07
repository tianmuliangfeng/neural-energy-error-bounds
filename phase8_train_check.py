"""Verify the gradient, identity transform and training on the six historical cases."""

import argparse
import csv
import json
from fractions import Fraction
from hashlib import sha256
from math import cos, sin
from pathlib import Path

import phase8_optimize as opt
from phase7_train import weight_bytes
from phase8_train import coordinate_data, train_case


ROOT = Path(__file__).resolve().parent
RECORD = ROOT/"phase8"/"development"/"training.json"


def gradient_check():
    p = [1.11*sin(1+i*.7) for i in range(32)]
    theta = [cos(.23+i) for i in range(32)]
    net = {"interface":"3/8","kappa":"10"}
    result = []
    for coordinate in ("physical","resistance"):
        sides = coordinate_data(Fraction(3,8),10,coordinate)
        grid = opt.quadrature(net,sides,5,7)
        loss,g,_ = opt.value_gradient(p,grid)
        h = 1e-4
        upper = opt.linear_fit([v+h*x for v,x in zip(p,theta)],grid)[0]
        lower = opt.linear_fit([v-h*x for v,x in zip(p,theta)],grid)[0]
        fd = (upper-lower)/(2*h)
        derivative = opt.dot(theta,g)
        if abs(derivative-fd)>1e-7:
            raise AssertionError("Training gradient independent centered difference failed")
        result.append(dict(coordinate=coordinate,loss=loss,reverse_gradient=derivative,
                           centered_difference=fd,absolute_difference=abs(derivative-fd)))
    return result


def check():
    receipt = {"directional_derivative_check":gradient_check(), "unit_material_checks":[],
               "phase7_regressions":[]}
    for strategy in ("legacy","improved"):
        net,xt,_ = train_case("1/2",1,"physical",strategy)
        alt,rt,_ = train_case("1/2",1,"resistance",strategy)
        alt.pop("coordinate")
        if alt != net or xt["deep_history"]!=rt["deep_history"]:
            raise AssertionError("Unit-material identity regression failed")
        receipt["unit_material_checks"].append(dict(training=strategy,weights_and_history_identical=True))
    with (ROOT/"phase7"/"evidence"/"case_summary.csv").open(newline="",encoding="utf-8") as stream:
        cases = list(csv.DictReader(stream))
    for case in cases:
        for strategy in ("legacy","improved"):
            for coordinate in ("physical","resistance"):
                name = case["case"]
                net,trace,_ = train_case(case["interface"],case["kappa"],coordinate,strategy)
                legacy = strategy=="legacy" and coordinate=="physical"
                if legacy and weight_bytes(net)!=(ROOT/"phase7"/"evidence"/"weights"/f"{name}.json").read_bytes():
                    raise AssertionError(f"Different phase-seven physical weights for {name}")
                initial = trace["deep_initial_weights_sha256"]
                digest = sha256(weight_bytes(net)).hexdigest()
                if (initial == digest or not all(len(net[k])==4 for k in ("W1","b1","W2","b2","w3"))
                        or any(len(row)!=2 for row in net["W1"]) or any(len(row)!=4 for row in net["W2"])):
                    raise AssertionError("Frozen weights or architecture invariant failed")
                item = dict(case=name,interface=case["interface"],kappa=case["kappa"],
                            coordinate=coordinate,training=strategy,weights_sha256=digest,
                            initial_weights_sha256=initial,
                            historical_weight_file_byte_equal=True if legacy else None,
                            logged_deep_events=len(trace["deep_history"]),parameter_count=37)
                receipt["phase7_regressions"].append(item)
                print(name,coordinate,strategy,digest[:12],flush=True)
    return receipt


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    result = check()
    if args.record:
        RECORD.parent.mkdir(parents=True,exist_ok=True)
        with RECORD.open("x",encoding="utf-8",newline="\n") as out:
            out.write(json.dumps(result,indent=2)+"\n")
    elif result!=json.loads(RECORD.read_bytes()):
        raise ValueError("Phase-eight development training disagrees with archive")
    print("Verified 24 historical case-arm training results and two identity transformations.",flush=True)
