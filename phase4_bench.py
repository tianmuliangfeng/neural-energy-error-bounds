"""Paired cold requests, from-zero batches and repeated-geometry workloads.

Each batch contains every (material, load) once. Subsequent batches rebuild
all problem, right-hand-side and trial objects. Only geometry/factors and the
trained load models survive. The repeated batch visits its cases in a new order.
Numerical truth and audit files never enter a timed request.
"""

import argparse
import csv
import json
from contextlib import ExitStack
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import phase3_stopping
import select_modes_2d as selector
import surrogate_2d
from modal_core import Problem, Projection, clear_geometry_caches, stream_mode, trial_basis
from phase3_local import clear_local_caches


HERE = Path(__file__).resolve().parent
METHODS = ("candidate", "global", "global_lean", "direct_p")
REGIMES = ("single", "batch", "reuse")


class GeometryFactors:
    """Reusable Gram factors on the fixed mesh, independent of every load and trial."""

    def __init__(self):
        self.entries = {}
        self.built = 0
        self.reused = 0

    def projection(self, gram, rhs):
        primary = getattr(gram, "__self__", None)
        problem = primary if isinstance(primary, Problem) else rhs.__self__
        root = (problem.kappa, isinstance(primary, Problem))
        return SharedProjection(gram, rhs, self, root)


class SharedProjection(Projection):
    """Apply a previously factored Gram column to a fresh right-hand side.

    A node identifies the ordered list of already accepted modes. Its children
    contain only geometry (orthogonalization row and norm), never coefficients,
    load evaluations, residuals, energies or certificates.
    """

    def __init__(self, gram, rhs, store, root):
        super().__init__(gram, rhs)
        self.store = store
        self.node = root

    def _transformed_rhs(self, mode, row):
        return self.rhs(mode) - sum((l*self._orth_rhs[j] for j, l in row), F(0))

    def gain(self, mode):
        item = self.store.entries.get((self.node, mode))
        if item is None or mode in self._selected:
            return super().gain(mode)
        _, row, norm = item
        return self._transformed_rhs(mode, row)**2 / norm

    def add(self, mode):
        if mode in self._selected:
            return F(0)
        key = (self.node, mode)
        item = self.store.entries.get(key)
        if item is None:
            count = len(self.modes)
            gain = super().add(mode)
            if len(self.modes) > count:
                self.store.built += 1
                self.node = self.store.built
                self.store.entries[key] = (self.node, self._rows[-1], self._norms[-1])
            return gain
        self.node, row, norm = item
        value = self._transformed_rhs(mode, row)
        gain = value**2 / norm
        self._orth_rhs.append(value)
        self._norms.append(norm)
        self._rows.append(row)
        self.modes.append(mode)
        self._selected.add(mode)
        self._pending.pop(mode, None)
        self.captured += gain
        self.store.reused += 1
        return gain


def lean_global(problem, trial, tol, projection):
    """The legacy twofold energy decisions with moment and history work omitted."""
    primal_value = problem.primal_value(trial)
    raw = primal_value + problem.tau_sq()

    def residual(w):
        return problem.load(w) - sum(c*problem.inner(z, w) for z, c in trial.items() if c)

    primal = projection(problem.inner, residual)
    dual = projection(lambda a, b: problem.inner(a, b, True), problem.dual_rhs)

    def outcome(stage):
        upper, lower = raw-dual.captured, primal.captured
        assert 0 <= lower <= upper
        status = None
        if lower > tol**2:
            status = "above_tolerance"
        elif upper <= tol**2 and upper <= 4*lower:
            status = "certified"
        elif stage == "cap":
            status = "tolerance_only" if upper <= tol**2 else "undecided"
        if status:
            return dict(status=status, route=stage, lower_sq=lower, upper_sq=upper, primal_value=primal_value)

    for p in (2, 7):
        for w in trial_basis(p):
            primal.add(w)
        result = outcome("witness")
        if result:
            return result
    selected = set()
    for p in range(3, 7):
        for b in selector.smooth_space(p):
            dual.add(b)
        result = outcome(f"p{p}:smooth")
        if result:
            return result
        available = [j for j in range(p+1) if j not in selected]
        while available:
            scores = [(j, dual.gain(stream_mode("hinge", 1, j))) for j in available]
            j, best = max(scores, key=lambda pair: pair[1])
            if not best:
                break
            dual.add(stream_mode("hinge", 1, j))
            selected.add(j)
            available.remove(j)
            result = outcome(f"p{p}:L{j}")
            if result:
                return result
    for t in problem.tau:
        mode = selector.Mode(selector.scale(t.left, -1), selector.scale(t.right, -1), selector.primitive(t.y))
        if dual.gain(mode):
            dual.add(mode)
            result = outcome("load_lift")
            if result:
                return result
    return outcome("cap")


class MethodSession:
    def __init__(self, method, solver):
        self.method = method
        self.solver = solver
        self.models = {}
        self.geometry = GeometryFactors()

    def run(self, load, k, tol):
        method = self.method
        initial_built, initial_reuse = self.geometry.built, self.geometry.reused
        start = perf_counter()
        trained = method != "direct_p" and load not in self.models
        if trained:
            self.models[load] = surrogate_2d.train(selector.load_family(load))
        t1 = perf_counter()
        if method != "direct_p":
            problem = Problem(k, selector.load_family(load))
            trial = self.models[load].predict(k)
        t2 = perf_counter()
        if method == "direct_p":
            data = phase3_stopping.direct_result(k, tol, load, 2)
            data["route"] = f"primal{data['trial_degree']}:flux{data['stage']}"
        elif method == "global":
            result = selector.certify(problem, trial, tol, factor=2, witness_degree=7)
            data = dict(status=result.status, upper_sq=result.upper_sq, lower_sq=result.lower_sq,
                        route=f"p{result.trace[-1]['stage']}:{result.trace[-1]['action']}",
                        primal_value=result.primal_value)
        elif method == "global_lean":
            data = lean_global(problem, trial, tol, self.geometry.projection)
        else:
            data = self.solver.certify_prediction(problem, trial, tol)
        end = perf_counter()
        training_time = t1-start if trained else 0.0
        out = dict(status=data["status"], route=data["route"], lower_sq=data["lower_sq"],
                   upper_sq=data["upper_sq"], primal_value=data.get("primal_value", ""),
                   trial_degree=data["trial_degree"] if method == "direct_p" else self.models[load].degree,
                   trained=int(trained), train_sec=training_time, prepare_sec=(t2-start)-training_time,
                   certify_sec=end-t2, total_sec=end-start,
                   baseline_factor_columns_built=self.geometry.built-initial_built,
                   baseline_factor_columns_reused=self.geometry.reused-initial_reuse)
        if method == "candidate":
            for key, value in data.items():
                if key not in out and isinstance(value, (str, int, bool, float, F)):
                    out[f"candidate_{key}"] = value
        return out


def reset(solver):
    solver.clear_caches()
    clear_local_caches()
    clear_geometry_caches()


def run_sequence(solver, method, regimes, cases, metadata, tol, rows, batches):
    reset(solver)
    session = MethodSession(method, solver)
    with ExitStack() as stack:
        # Original dense solvers receive the same opportunity to reuse geometric
        # decompositions as the candidate. A fresh projection surrounds every RHS.
        for module in (surrogate_2d, selector, phase3_stopping):
            stack.enter_context(patch.object(module, "Projection", session.geometry.projection))
        for regime, inputs in zip(regimes, cases):
            assert len(set(inputs)) == len(inputs)
            run_rows = []
            start = perf_counter()
            for slot, (load, k) in enumerate(inputs):
                data = session.run(load, k, tol)
                run_rows.append(dict(**metadata, regime=regime, method=method, case_slot=slot,
                                     load=load, kappa=k, tolerance=tol, **data))
            elapsed = perf_counter()-start
            rows.extend(run_rows)
            batches.append(dict(**metadata, regime=regime, method=method, cases=len(inputs),
                                order=" ".join(f"{load}@{k}" for load, k in inputs),
                                elapsed_sec=elapsed, train_sec=sum(r["train_sec"] for r in run_rows),
                                prepare_sec=sum(r["prepare_sec"] for r in run_rows),
                                certify_sec=sum(r["certify_sec"] for r in run_rows)))


def rotate(items, offset):
    n = offset % len(items)
    return items[n:] + items[:n]


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def benchmark(dataset, solver, smoke=False, output_dir=None):
    spec = json.loads((HERE / "phase4_protocol.json").read_text(encoding="utf-8"))
    assert tuple(spec["methods"]) == METHODS and tuple(spec["regimes"]) == REGIMES
    if dataset == "holdout":
        from phase4_audit import check_frozen
        lock_hash = check_frozen()
        if smoke:
            raise ValueError("Smoke tests use development materials")
    else:
        lock_hash = ""
    group = "development" if dataset == "dev" else "holdout"
    prefix = f"phase4_bench_{'smoke' if smoke else dataset}"
    destination = HERE if output_dir is None else Path(output_dir).expanduser().resolve()
    if output_dir is not None:
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise FileExistsError("Choose a new or empty output directory for a separate repeat")
    paths = {name: destination / f"{prefix}_{name}.csv" for name in ("runs", "batches", "summary")}
    if dataset == "holdout" and any(path.exists() for path in paths.values()):
        raise FileExistsError("The frozen holdout run has already produced results")
    tol = F(spec["absolute_tolerance"])
    loads = spec["loads"]
    kappas = list(map(F, spec[f"{group}_kappas"]))
    cases = [(load, k) for k in kappas for load in loads]
    repeats = int(spec["repetitions"])
    if smoke:
        cases, repeats = cases[:2], 1
    runs, batches = [], []
    for n in range(repeats):
        current = rotate(cases, n)
        later = rotate(list(reversed(current)), 1)
        if len(current) > 1 and later == current:
            later = list(reversed(current))
        for case in current:
            for pos, method in enumerate(rotate(METHODS, n+cases.index(case))):
                info = dict(dataset=dataset, round=n+1, method_slot=pos, lock_sha256=lock_hash)
                run_sequence(solver, method, ("single",), [[case]], info, tol, runs, batches)
        for pos, method in enumerate(rotate(METHODS, n)):
            info = dict(dataset=dataset, round=n+1, method_slot=pos, lock_sha256=lock_hash)
            run_sequence(solver, method, ("batch", "reuse"), (current, later), info, tol, runs, batches)
        print(f"{dataset} paired round {n+1}/{repeats}", flush=True)
    # Independently re-evaluate the common fixed prediction after the last clock.
    functionals = {}
    for load in loads:
        model = surrogate_2d.train(selector.load_family(load))
        for family, k in cases:
            if family == load:
                problem = Problem(k, selector.load_family(load))
                functionals[load, k] = problem.primal_value(model.predict(k))
    results = {}
    for r in runs:
        key = r["load"], r["kappa"]
        if r["method"] != "direct_p":
            value = functionals[key]
            if r["primal_value"] != "":
                assert F(r["primal_value"]) == value
            r["primal_value"] = value
        fixed = r["status"], r["lower_sq"], r["upper_sq"], r["primal_value"], r["route"]
        assert results.setdefault((key,r["method"]), fixed) == fixed
        if r["status"] == "certified":
            assert 0 <= r["lower_sq"] <= r["upper_sq"] <= tol**2 and r["upper_sq"] <= 4*r["lower_sq"]
    for case in cases:
        assert results[case,"global"][:4] == results[case,"global_lean"][:4]
    summary = []
    for regime in REGIMES:
        for method in METHODS:
            group_rows = [r for r in batches if r["regime"] == regime and r["method"] == method]
            values = [sum(r["elapsed_sec"] for r in group_rows if r["round"] == n+1) for n in range(repeats)]
            summary.append(dict(dataset=dataset, regime=regime, method=method, cases=len(cases),
                                repeats=repeats, median_sec=median(values), min_sec=min(values), max_sec=max(values),
                                **{f"round_{i+1}_sec": t for i, t in enumerate(values)}, lock_sha256=lock_hash))
    for name, data in (("runs",runs),("batches",batches),("summary",summary)):
        write(paths[name], data)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("dev", "holdout"))
    parser.add_argument("--smoke", action="store_true", help="development only, two cases in a single rotation")
    parser.add_argument("--output-dir", type=Path, help="new or empty directory for a separate reproducibility run")
    args = parser.parse_args()
    import phase4_solver
    benchmark(args.dataset, phase4_solver, args.smoke, args.output_dir)
