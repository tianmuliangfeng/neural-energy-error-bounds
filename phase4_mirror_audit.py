"""Separate code lock, development cache stress test and final mirror-holdout audit."""

import argparse
import ast
import json
from fractions import Fraction as F
from math import isfinite

import phase4_audit as first


HERE = first.HERE
PROTOCOL = HERE / "phase4_mirror_protocol.json"
LOCK = HERE / "phase4_mirror_lock.json"
RECEIPT = HERE / "phase4_mirror_holdout_receipt.json"


def protocol():
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def check_parent(config):
    if first.check_frozen() != config["parent_lock_sha256"]:
        raise ValueError("Original algorithm lock differs")
    if first.digest(first.RECEIPT) != config["parent_holdout_receipt_sha256"]:
        raise ValueError("Original holdout receipt differs")
    receipt = json.loads(first.RECEIPT.read_text(encoding="utf-8"))
    for name, digest in receipt["benchmark_sha256"].items():
        if first.digest(HERE / name) != digest:
            raise ValueError(f"Original archived data changed: {name}")
    old = first.protocol()
    for key in ("model_training_kappas", "development_kappas", "loads", "methods", "regimes",
                "maximum_effectivity", "absolute_tolerance", "repetitions"):
        assert old[key] == config[key]
    assert old["holdout_kappas"] == config["first_holdout_kappas"]
    first.check_split(config)
    new = set(map(F,config["holdout_kappas"]))
    assert new.isdisjoint(map(F,config["first_holdout_kappas"]))


def inputs():
    config = protocol()
    check_parent(config)
    files = first.inputs()
    pending = list(config["inputs_to_freeze"])
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = HERE / name
        files[name] = first.digest(path)
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                local = HERE / (module.replace(".", "/") + ".py")
                if local.is_file():
                    pending.append(local.relative_to(HERE).as_posix())
    return {"schema": 1, "sha256": dict(sorted(files.items()))}


def freeze():
    if LOCK.exists():
        return check_frozen()
    if RECEIPT.exists() or any(HERE.glob("phase4_mirror_bench_holdout_*.csv")):
        raise ValueError("Second holdout files exist without the original second lock")
    first.store_once(LOCK, inputs())
    return check_frozen()


def check_frozen():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    current = inputs()
    if current != locked:
        a, b = current["sha256"], locked["sha256"]
        changed = sorted(k for k in set(a)|set(b) if a.get(k) != b.get(k))
        raise ValueError(f"Second holdout lock changed: {', '.join(changed)}")
    return first.digest(LOCK)


def check_cache():
    from modal_core import Mode, ONE, Problem, primal_mode, trial_basis
    from phase4_core import bounds, prepare
    from phase4_mirror_solver import certify_prediction, clear_caches
    from select_modes_2d import load_family
    from surrogate_2d import ritz_label, train

    # Reuse exactly the same set of basis modes with changed coefficients,
    # then switch the support, kappa and applied load. Rebuild each from zero.
    samples = []
    for name in protocol()["loads"]:
        source = load_family(name)
        model = train(source)
        for k in map(F,protocol()["development_kappas"]):
            base = model.predict(k)
            mild, strong, extra, generic = dict(base), dict(base), dict(base), dict(base)
            probe = primal_mode("left",1,1)
            mild[probe] += F(1,128)
            strong[probe] += F(1,4)
            extra[primal_mode("right",6,2)] = F(-1,64)
            generic[Mode((0,1,-1),(0,),(0,1,0,-1))] = F(1,3)
            for trial in (base,mild,strong,extra,generic):
                samples.append((name,k,trial))
    keys = ("route","status","primal_value","lower_sq","upper_sq")
    def one(name,k,trial):
        p = Problem(k,load_family(name))
        result = certify_prediction(p,trial,F(3,200))
        assert p.primal_value(trial) == result["primal_value"]
        return result
    cold = []
    for sample in samples:
        clear_caches()
        result = one(*sample)
        cold.append(tuple(result[key] for key in keys))
    clear_caches()
    hits = 0
    routes = set()
    for i,(name,k,trial) in enumerate(samples):
        # Reverse the insertion order independently of coefficient changes.
        result = one(name,k,dict(reversed(trial.items())))
        assert cold[i] == tuple(result[key] for key in keys)
        hits += bool(result["layout_reused"])
        routes.add(result["geometry_route"])
        if i%5:
            assert cold[i][2] != cold[i-i%5][2]
    assert hits > 0 and routes == {"hierarchical","polynomial"}
    bad = dict(samples[-1][2])
    bad[Mode(ONE,ONE,ONE)] = F(1)
    try:
        certify_prediction(Problem(samples[-1][1],load_family(samples[-1][0])),bad,F(3,200))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid exterior trace accepted after cache reuse")
    name, k, tol = "split_y", F(10), F(3,200)
    p = Problem(k,load_family(name))
    external = ritz_label(k,p.loads,trial_basis(6))
    value = p.primal_value(external)
    q6 = bounds(p,external,prepare(6),primal_value=value)
    q8 = bounds(p,external,prepare(8),primal_value=value)
    assert q6["lower_sq"]==0 and q6["upper_sq"]>0
    assert 0 < q8["upper_sq"] <= min(tol**2,4*q8["lower_sq"])
    clear_caches()
    enriched = certify_prediction(p,external,tol)
    warmed = certify_prediction(p,dict(reversed(external.items())),tol)
    assert enriched["route"] == "mirror6+mirror8" and enriched["status"] == "certified"
    assert enriched["primal_value"] == value and enriched["mirror8_calls"] == 1
    assert (enriched["lower_sq"],enriched["upper_sq"]) == (q8["lower_sq"],q8["upper_sq"])
    assert all(enriched[key]==warmed[key] for key in keys) and warmed["new_block_dofs"]==0
    print(f"Matched {len(cold)} cold and warm exact outputs on four development materials, "
          f"with {hits} layout cache hits; invalid exterior trace rejected. "
          "The external Q6 Ritz trial passed Q8 on cold and reused factors.")


def audit():
    config = protocol()
    lock_sha = check_frozen()
    paths = {key: HERE / f"phase4_mirror_bench_holdout_{key}.csv" for key in ("runs","batches","summary")}
    hashes = {path.name:first.digest(path) for path in paths.values()}
    evidence = {"algorithm_lock_sha256":lock_sha, "benchmark_sha256":hashes}
    if RECEIPT.exists():
        assert json.loads(RECEIPT.read_text(encoding="utf-8")) == evidence
    rows = {key:first.read_csv(path.name) for key,path in paths.items()}
    for r in rows["runs"]:
        if r["method"] == "candidate":
            parts = [float(r[f"candidate_{name}_sec"]) for name in ("value","mirror","fallback")]
            assert all(isfinite(x) and x >= 0 for x in parts)
            assert sum(parts) <= float(r["certify_sec"])+1e-9
            assert int(r["candidate_layout_built"]) in (0,1) and int(r["candidate_layout_reused"]) in (0,1)
            assert int(r["candidate_new_block_dofs"]) >= 0
            assert r["candidate_geometry_route"] in ("hierarchical","polynomial")
            m6, m8 = (float(r[f"candidate_mirror{deg}_sec"]) for deg in (6,8))
            assert m6 >= 0 and m8 >= 0 and abs(m6+m8-parts[1]) < 1e-8
            assert int(r["candidate_mirror8_calls"]) == int("+mirror8" in r["route"])
            assert int(r["candidate_new_block_dofs"]) == sum(
                int(r[f"candidate_mirror{deg}_new_block_dofs"]) for deg in (6,8))
    # The parent audit's candidate-specific checks concern its residual stage.
    # Use the mirror's own method identity in those two shared validators.
    def label(method):
        return "mirror" if method=="candidate" else method
    mirror_rows = [dict(r,method=label(r["method"])) for r in rows["runs"]]
    mirror_config = dict(config,methods=list(map(label,config["methods"])))
    checked = first.audit_runs(mirror_config,"holdout",mirror_rows,lock_sha)
    groups = {(kind,ri,"candidate" if method=="mirror" else method): rr
              for (kind,ri,method),rr in checked.items()}
    first.audit_aggregates(config,"holdout",groups,rows["batches"],rows["summary"],lock_sha)
    outcomes = first.audit_certificates(mirror_config,mirror_rows)
    print(f"Second holdout, {len(mirror_rows)} decisions. Unique statuses: {dict(outcomes)}")
    if not RECEIPT.exists():
        assert hashes == {p.name:first.digest(p) for p in paths.values()} and lock_sha == check_frozen()
        first.store_once(RECEIPT,evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","check","cache","audit"))
    args = parser.parse_args()
    if args.action == "cache":
        check_cache()
    elif args.action == "audit":
        audit()
    else:
        print(freeze() if args.action=="freeze" else check_frozen())
