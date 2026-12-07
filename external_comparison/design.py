"""Frozen sampling frame and deterministic stress weights for the comparison."""
import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WEIGHTS = PROJECT / "completion" / "evidence" / "weights"
TARGETS = ["1/8", "1/64", "1/1000", "1/10000"]
PARENTS = ["a0_k1_constant_resistance", "a1_k2_reciprocal_physical"]
METHODS = ["grundler", "hermite"]
CAP = 2048
SECONDS = 15


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())
    temp.replace(path)


def cases():
    trained = sorted(WEIGHTS.glob("*.json"))
    assert len(trained) == 24
    out = {p.stem: p for p in trained}
    for name in PARENTS:
        for mode in ["wide", "steep", "wide_steep"]:
            key = f"{name}__{mode}"
            out[key] = HERE / "stress_weights" / (key + ".json")
    return out


def stress(parent, mode):
    net = json.loads((WEIGHTS / (parent + ".json")).read_text())
    if "wide" in mode:
        net["W1"] += [["6","2"], ["-3","5"], ["4","-7"], ["5","5"]]
        net["b1"] += ["-3","-1","2","-5"]
        for row in net["W2"]:
            row += ["0"] * 4
        for i in range(4):
            row = ["0"] * 8
            row[i], row[i+4], row[4+(i+1)%4] = "1/4","3/2","-1/4"
            net["W2"].append(row)
        net["b2"] += ["0","1/8","-1/8","1/4"]
        net["w3"] += ["1/16","-1/20","1/24","1/28"]
    if "steep" in mode:
        net["W1"] = [[str(8*Fraction(v)) for v in row] for row in net["W1"]]
        net["b1"] = [str(8*Fraction(v)) for v in net["b1"]]
    return net


def schedule():
    keys = list(cases())
    # Independent timing repeats on both trained parents and their joint stresses.
    repeat = [k for p in PARENTS for k in (p, p+"__wide_steep")]
    for r, group in enumerate([keys, repeat[1:]+repeat[:1], repeat[2:]+repeat[:2]]):
        for key in group:
            order = METHODS if (keys.index(key)+r)%2 == 0 else METHODS[::-1]
            for method in order:
                yield r+1, key, method


def register():
    path = HERE / "protocol.json"
    if path.exists():
        raise SystemExit("Protocol already registered")
    paths = cases()
    for key,p in paths.items():
        if "__" in key:
            save(p, stress(*key.split("__")))
    inputs = {k: {"path":p.relative_to(PROJECT).as_posix(),"sha256":digest(p),
                  "cohort":"stress" if "__" in k else "trained"} for k,p in paths.items()}
    save(path,dict(registered_utc=now(), frozen_inputs=inputs,
        upstream_commit="4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a",
        signed_functional="int a*(vx^2+vy^2)-2*f*v dx dy, physical f throughout",
        thresholds_full_width=TARGETS, leaf_cap=CAP, seconds_per_method_per_weight=SECONDS,
        time_stop="soft wall deadline, atomic operations may finish; retain latest proven enclosure",
        counts="separate live leaves, actual point evaluations, interval boxes and cumulative elapsed seconds",
        primary="all 30 inputs, round 1; success iff exact rational endpoint gap <= requested width",
        timing_repeats="two extra rounds on the two fixed parents and their wide_steep variants",
        timing="sequential fresh worker for each cumulative coarse-to-fine sweep; report adapter time at checkpoint and cold whole sweep separately",
        comparisons="report failure counts and last certified intervals; within-target paired ratios only where both succeed",
        schedule=list(schedule()), generator_sha256=digest(Path(__file__))))


def verify_protocol():
    p = json.loads((HERE / "protocol.json").read_text())
    assert p["generator_sha256"] == digest(Path(__file__))
    assert p["schedule"] == [list(t) for t in schedule()]
    for key, path in cases().items():
        assert digest(path) == p["frozen_inputs"][key]["sha256"], key
        if "__" in key:
            assert json.loads(path.read_bytes()) == stress(*key.split("__"))
    return p


if __name__ == "__main__":
    register()
