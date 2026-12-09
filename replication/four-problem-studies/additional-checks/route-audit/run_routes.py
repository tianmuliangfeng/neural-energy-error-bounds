"""Recompute two post hoc certificate routes on a frozen four-problem pool."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def read_json(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(args):
    # Import the exact public assessment and certificate implementations.
    os.environ["V2_ANC"] = str(args.anc.resolve())
    v2 = args.study.resolve()
    sys.path[:0] = [str(v2 / "experiments" / "assessment"), str(v2)]
    import trial
    from completion_cert import certify_file, decode
    from completion_fem import get_witness
    from completion_load import sqrt_upper
    from distance import BITS, Reference
    from phase5_certify import decision
    from phase5_data import DiffusionCase

    class MatchedReference(Reference):
        def __init__(self, a, k, snapshot):
            self.case = DiffusionCase(a, k, ())
            self.solve = snapshot
            self.eta = sqrt_upper(snapshot["upper_sq"], BITS)
            self.degrees = tuple(snapshot["degrees"])
            self._patches = {}

    pool = v2 / "full_run" / "AB"
    assessment = v2 / "full_run" / "assessment"
    lock = read_json(assessment / "lock.json")
    manifest = read_json(pool / "candidates.json")["candidates"]
    group = lock["groups"][args.problem]
    shared = read_json(assessment / "receipts" / f"r1_{args.problem}_shared.json")
    require(sha256((assessment / "lock.json").read_bytes()).hexdigest() == shared["protocol_sha256"],
            "Wrong original protocol")
    require(len(group) == len(set(group)) == 48, "Invalid candidate order")
    a, k, load, *_ = decode(pool / manifest[group[0]]["path"])
    cache = {}
    refs = {}
    model = None

    def reference(role):
        nonlocal model
        if role not in refs:
            if model is None:
                model = get_witness(a, k, load, 0 if load == "constant" else 8)
            target, cap = ((trial.TARGET, 10) if role == "base" else (trial.TARGET / 16, 12))
            snap = model.current()
            while snap["eta_sq"] > target and model.refine(cap):
                snap = model.current()
            archived = next(b for b in shared["builds"] if b["role"] == role)
            require(snap["field"] == archived["field"], f"Shared {role} field mismatch")
            for key in ("primal_score", "dual_energy", "upper_sq", "oscillation"):
                require(snap[key] == Fraction(archived[key]), f"{role} {key} mismatch")
            refs[role] = MatchedReference(a, k, snap)
        return refs[role]

    def distance_stage(role, net, coord):
        return reference(role).assess(net, coord, trial.TARGET, trial.CAP, trial.TOL)

    rows = []
    trial.reset()
    for i, candidate in enumerate(group):
        item = manifest[candidate]
        path = pool / item["path"]
        aa, kk, ll, net, coord, digest = decode(path)
        require((aa, kk, ll) == (a, k, load) and digest == lock["weights"][candidate] == item["sha256"],
                f"Weight or problem mismatch: {candidate}")
        if args.route == "cached_adaptive":
            raw = certify_file(path, cache=cache)
            require(raw["weights_sha256"] == digest, candidate)
            take = ("lower_sq", "upper_sq", "nodes", "panels", "load_degree", "degrees", "stop_reason")
            row = {field: raw[field] for field in take}
        else:
            base = distance_stage("base", net, coord)
            stages = [base]
            if base["decision"] == "undecided":
                stages.append(distance_stage("enriched", net, coord))
            row = dict(base=base, lower_sq=max(s["lower_sq"] for s in stages),
                       upper_sq=min(s["upper_sq"] for s in stages),
                       nodes=sum(s["nodes"] for s in stages), panels=sum(s["panels"] for s in stages))
            if len(stages) == 2:
                row["enriched"] = stages[1]
        require(0 <= row["lower_sq"] <= row["upper_sq"], candidate)
        row.update(candidate=candidate, weights_sha256=digest,
                   decision=decision(row["lower_sq"], row["upper_sq"], trial.TOL))
        rows.append(row)
        if (i + 1) % 12 == 0:
            print(args.problem, args.route, i + 1, flush=True)
    receipt = dict(problem=args.problem, route=args.route, protocol_sha256=shared["protocol_sha256"],
                   rows=rows)
    out = args.out / f"{args.problem}_{args.route}.json"
    args.out.mkdir(exist_ok=True, parents=True)
    blob = (json.dumps(receipt, default=str, separators=(",", ":")) + "\n").encode()
    if out.is_file():
        require(out.read_bytes() == blob, f"Changed result: {out}")
    else:
        tmp = out.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(out)
    print(dict(Counter(r["decision"] for r in rows)), sum(r["nodes"] for r in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path, help="arxiv_v2 from abc-replication.zip")
    parser.add_argument("--anc", required=True, type=Path, help="directory containing both v1 ZIPs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--problem", required=True, choices=("P1", "P2", "P3", "P4"))
    parser.add_argument("--route", required=True, choices=("cached_adaptive", "matched_distance"))
    run(parser.parse_args())
