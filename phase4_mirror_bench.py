"""Independent paired test of a fixed mirror-based solver on new materials.

The four method implementations, training, geometric-factor storage, per-request
clocks and paired batch timers are those of the first frozen experiment.
"""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path
from statistics import median

from phase4_bench import HERE, METHODS, REGIMES, rotate, run_sequence, write


def run_paired(cases, solver, tol, repeats, dataset, lock_hash):
    runs, batches = [], []
    for n in range(repeats):
        current = rotate(cases, n)
        later = rotate(list(reversed(current)), 1)
        if len(current) > 1 and later == current:
            later = list(reversed(current))
        for case in current:
            for pos, method in enumerate(rotate(METHODS, n + cases.index(case))):
                metadata = dict(dataset=dataset, round=n+1, method_slot=pos, lock_sha256=lock_hash)
                run_sequence(solver, method, ("single",), [[case]], metadata, tol, runs, batches)
        for pos, method in enumerate(rotate(METHODS, n)):
            metadata = dict(dataset=dataset, round=n+1, method_slot=pos, lock_sha256=lock_hash)
            run_sequence(solver, method, ("batch", "reuse"), (current, later), metadata, tol, runs, batches)
        print(f"mirror {dataset} paired round {n+1}/{repeats}", flush=True)
    return runs, batches


def verify_decisions(cases, runs, tol):
    by_case = {}
    for r in runs:
        key = r["load"], r["kappa"]
        status, lower, upper = r["status"], r["lower_sq"], r["upper_sq"]
        assert 0 <= lower <= upper
        if status == "certified":
            assert upper <= tol**2 and upper <= 4*lower
        values = status, lower, upper, r["primal_value"], r["route"]
        assert by_case.setdefault((key, r["method"]), values) == values
    for case in cases:
        assert by_case[case,"global"][:4] == by_case[case,"global_lean"][:4]
        assert by_case[case,"candidate"][3] == by_case[case,"global"][3]


def benchmark(smoke=False, output_dir=None):
    import phase4_mirror_solver
    if smoke:
        dataset, lock_hash = "dev", ""
        # Only existing development data can be used while the new suite is sealed.
        spec = json.loads((HERE / "phase4_protocol.json").read_text(encoding="utf-8"))
        cases = [(name, F(spec["development_kappas"][0])) for name in spec["loads"][:2]]
        repeats = 1
    else:
        from phase4_mirror_audit import check_frozen
        dataset, lock_hash = "holdout", check_frozen()
        spec = json.loads((HERE / "phase4_mirror_protocol.json").read_text(encoding="utf-8"))
        cases = [(name, F(k)) for k in spec["holdout_kappas"] for name in spec["loads"]]
        repeats = spec["repetitions"]
        assert len(set(cases)) == len(cases) == 9 and repeats == 4
    assert tuple(spec["methods"]) == METHODS and tuple(spec["regimes"]) == REGIMES
    dest = HERE if output_dir is None else Path(output_dir).expanduser().resolve()
    if output_dir is not None:
        dest.mkdir(exist_ok=True, parents=True)
        if any(dest.iterdir()):
            raise FileExistsError("A separate repetition requires a new or empty output directory")
    stem = f"phase4_mirror_bench_{'smoke' if smoke else dataset}"
    paths = {key: dest / f"{stem}_{key}.csv" for key in ("runs", "batches", "summary")}
    if not smoke and any(path.exists() for path in paths.values()):
        raise FileExistsError("The independent holdout output already exists")
    tol = F(spec["absolute_tolerance"])
    runs, batches = run_paired(cases, phase4_mirror_solver, tol, repeats, dataset, lock_hash)
    verify_decisions(cases, runs, tol)
    summary = []
    for regime in REGIMES:
        for method in METHODS:
            records = [r for r in batches if r["regime"] == regime and r["method"] == method]
            values = [sum(r["elapsed_sec"] for r in records if r["round"] == i+1) for i in range(repeats)]
            summary.append(dict(dataset=dataset, regime=regime, method=method, cases=len(cases),
                                repeats=repeats, median_sec=median(values), min_sec=min(values), max_sec=max(values),
                                **{f"round_{i+1}_sec": t for i, t in enumerate(values)}, lock_sha256=lock_hash))
    for name, data in (("runs", runs), ("batches", batches), ("summary", summary)):
        write(paths[name], data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-smoke", action="store_true", help="two previously used development inputs, one rotation")
    parser.add_argument("--output-dir", type=Path, help="new or empty directory for independent repeat timings")
    args = parser.parse_args()
    benchmark(args.dev_smoke, args.output_dir)
