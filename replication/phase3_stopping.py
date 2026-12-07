"""End-to-end comparison of global and interface-patch stopping on held-out fields.

The primary workload and its tolerances are frozen from study_2d.csv. Independently
generated Fourier CSVs are read only by audit(), after all decisions and timings.
"""

import argparse
import csv
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter

import direct_p_fem_2d as direct
from modal_core import Problem, Projection, clear_geometry_caches
from select_modes_2d import certify, load_family
from study_2d import CONTRASTS, LOADS, STRICT, write_rows
from surrogate_2d import train


HERE = Path(__file__).resolve().parent
METHODS = ("global", "patch", "direct_p")
SETTINGS = (("absolute", F(3, 100)), ("absolute", STRICT), ("factor2", STRICT))
HALFWIDTH = F(1, 4)
DEGREE = 4


def direct_result(k, tol, name, factor):
    if factor is None:
        last = direct.run(k, tol, name)[-1]
        return dict(status="certified", upper_sq=last["eta_sq"], lower_sq=F(0),
                    primal_value=-last["primal_score"], stage=last["degree"],
                    bulk_dofs=last["dual_dofs"], witness_dofs=0, trial_degree=last["degree"])

    # Find the direct method's first absolutely certified Qp field. Freeze it
    # while tightening its certificate. An enriched Ritz space supplies an
    # independent lower bound via nested Galerkin Pythagoras. The future primal
    # factorizations reuse all previous modes.
    prob = Problem(k, load_family(name))
    primary = Projection(prob.inner, prob.load)
    dual = Projection(lambda x, y: prob.inner(x, y, True), prob.dual_rhs)
    primal_p = 1
    predicted_degree = 0
    base = prob.tau_sq()
    lower = F(0)
    for q in range(2, 10):
        if predicted_degree == 0:
            direct.raise_primal(primary, q)
            primal_p = q
            energy = primary.captured
        direct.raise_dual(dual, q)
        upper = base - dual.captured - energy
        assert upper >= 0
        if predicted_degree == 0 and upper <= tol**2:
            predicted_degree = q
            # Materialize the field the direct solver would return, before the
            # larger primal trial space is used to bound its remaining error.
            fixed_field = primary.coefficients()
        if predicted_degree:
            for t in range(primal_p + 1, q + 3):
                direct.raise_primal(primary, t)
            primal_p = q + 2
            lower = primary.captured - energy
            assert 0 <= lower <= upper
            if upper <= factor**2 * lower:
                correction = dual.coefficients()
                assert fixed_field and correction
                return dict(status="certified", upper_sq=upper, lower_sq=lower,
                            primal_value=-energy, stage=q, bulk_dofs=len(dual.modes),
                            witness_dofs=len(primary.modes), trial_degree=predicted_degree)
    return dict(status="undecided", upper_sq=upper, lower_sq=lower, primal_value=-energy,
                stage=q, bulk_dofs=len(dual.modes), witness_dofs=len(primary.modes),
                trial_degree=predicted_degree or q)


class LocalChecks:
    deferred_witness_stage = None

    def __init__(self, width, degree):
        self.width = width
        self.degree = degree
        self.energy_calls = 0
        self.energy_sec = 0.0
        self.moment_sec = 0.0
        self.moments = []

    def energy(self, problem, trial, corr, upper_sq):
        from phase3_local import local_energy
        start = perf_counter()
        bounds = local_energy(problem, trial, corr, upper_sq,
                              halfwidth=self.width, degree=self.degree)
        self.energy_sec += perf_counter() - start
        self.energy_calls += 1
        return bounds

    def before(self, problem, trial, corr, upper_sq, *, stage, j, old):
        if old["certain_missing"]:
            return
        from phase3_local import analyze
        start = perf_counter()
        report = analyze(problem, trial, corr, upper_sq, j=j, old=old,
                         halfwidth=self.width, degree=self.degree)
        self.moment_sec += perf_counter() - start
        center, radius_sq = report["patch_center"], report["patch_radius_sq"]
        current = old["current_jump"]
        proved = (current-center)**2 > radius_sq
        assert proved == report["certain_missing"]  # The old interval was inconclusive.
        self.moments.append(dict(stage=stage, j=j, center=center, radius_sq=radius_sq,
                                 current=current, proved=proved))


def run_predictor(model, k, tol, load, factor, local=None):
    problem = Problem(k, load_family(load))
    trial = model.predict(k)
    result = certify(problem, trial, tol, factor=factor, witness_degree=7 if factor else 6,
                     before_mode=local.before if local else None,
                     patch_stop=local.energy if local else None,
                     defer_witness_to=local.deferred_witness_stage if local and factor else None)
    patches = [s for s in result.trace if s["action"] == "patch_energy"]
    data = dict(status=result.status, upper_sq=result.upper_sq, lower_sq=result.lower_sq,
                primal_value=result.primal_value, stage=result.trace[-1]["stage"],
                bulk_dofs=result.bulk_dofs, witness_dofs=result.witness_dofs,
                selected=" ".join(map(str, result.degrees)),
                returned_at=result.trace[-1]["action"],
                global_witness=int(any(s["action"] == "witness" for s in result.trace)),
                added_events=sum("before_diagnostic" in s for s in result.trace),
                endpoint_background_upper_sq=result.trace[-1].get("background_upper_sq", result.upper_sq),
                endpoint_global_lower_sq=result.trace[-1].get("global_witness_sq", result.lower_sq))
    if local:
        assert len(patches) == local.energy_calls <= 1
        if patches:
            s = patches[0]
            evidence = s["patch_evidence"]
            data.update(patch_upper_sq=s["patch_upper_sq"], patch_lower_sq=s["patch_lower_sq"],
                        patch_stage=s["stage"], patch_input_upper_sq=s["background_upper_sq"],
                        outside_floor_sq=evidence["outside_floor_sq"], inside_gap_sq=evidence["inside_gap_sq"],
                        patch_primal_dofs=evidence["primal_dofs"], patch_flux_dofs=evidence["flux_dofs"])
    return data


def read_csv(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def profile_stages(prefix="phase3_stop", local_class=LocalChecks):
    """Single extra cold run, kept out of the three rotating headline measurements."""
    from contextlib import ExitStack
    from unittest.mock import patch

    rows = []
    totals = Counter()

    def timed(operation):
        def measure(projection, *args):
            # Only the two full-domain projections carry one of these bound methods.
            # Operations on compact-space factors are inside a local callback timer.
            if isinstance(getattr(projection.gram, "__self__", None), Problem):
                group = "global_primal_sec"
            elif isinstance(getattr(projection.rhs, "__self__", None), Problem):
                group = "global_flux_sec"
            else:
                return operation(projection, *args)
            start = perf_counter()
            value = operation(projection, *args)
            totals[group] += perf_counter() - start
            return value
        return measure

    with ExitStack() as stack:
        for name in ("add", "gain", "coefficients"):
            stack.enter_context(patch.object(Projection, name, timed(getattr(Projection, name))))
        for load in LOADS:
            model = train(load_family(load))
            for k in CONTRASTS:
                for setting, tol in SETTINGS:
                    factor = 2 if setting == "factor2" else None
                    for method in METHODS:
                        cold()
                        totals.clear()
                        start = perf_counter()
                        local = local_class(HALFWIDTH, DEGREE) if method == "patch" else None
                        if method == "direct_p":
                            result = direct_result(k, tol, load, factor)
                        else:
                            result = run_predictor(model, k, tol, load, factor, local)
                        elapsed = perf_counter() - start
                        assert result["status"] == "certified"
                        parts = dict(global_primal_sec=totals["global_primal_sec"],
                                     global_flux_sec=totals["global_flux_sec"],
                                     local_energy_sec=local.energy_sec if local else 0,
                                     local_moment_sec=local.moment_sec if local else 0)
                        residual = elapsed - sum(parts.values())
                        assert residual >= 0
                        rows.append(dict(load=load, kappa=k, setting=setting, tolerance=tol,
                                         method=method, elapsed_sec=elapsed, **parts,
                                         other_sec=residual))
    write_rows(f"{prefix}_profile.csv", rows)


def cold():
    from phase3_local import clear_local_caches
    clear_local_caches()
    clear_geometry_caches()


def benchmark(repetitions, width=HALFWIDTH, degree=DEGREE, *, prefix="phase3_stop", local_class=LocalChecks):
    times = []
    states = []
    diagnostics = []
    for load in LOADS:
        training = []
        for _ in range(repetitions):
            cold()
            start = perf_counter()
            model = train(load_family(load))
            training.append(perf_counter() - start)
        for k in CONTRASTS:
            for setting, tol in SETTINGS:
                factor = 2 if setting == "factor2" else None
                case = dict(load=load, kappa=k, setting=setting, tolerance=tol)
                solutions = {}
                samples = {m: [] for m in METHODS}
                patch_energy, patch_moment, orders = [], [], []
                for repeat in range(repetitions):
                    first = (len(times) + repeat) % len(METHODS)
                    order = METHODS[first:] + METHODS[:first]
                    orders.append(" ".join(order))
                    for method in order:
                        cold()
                        start = perf_counter()
                        local = local_class(width, degree) if method == "patch" else None
                        if method == "direct_p":
                            result = direct_result(k, tol, load, factor)
                        else:
                            result = run_predictor(model, k, tol, load, factor, local)
                        samples[method].append(perf_counter()-start)
                        if local is not None:
                            patch_energy.append(local.energy_sec)
                            patch_moment.append(local.moment_sec)
                            result.update(patch_energies=local.energy_calls,
                                          local_moments=len(local.moments),
                                          newly_proved=sum(s["proved"] for s in local.moments))
                            if repeat == 0:
                                diagnostics.extend(dict(**case, moment_number=i, **s)
                                                   for i, s in enumerate(local.moments))
                        if repeat == 0:
                            solutions[method] = result
                        else:
                            assert result == solutions[method]
                for method, result in solutions.items():
                    states.append(dict(**case, method=method, **result))
                claim = solutions["patch"]
                row = dict(**case, halfwidth=width, local_degree=degree, repeats=repetitions,
                           training_sec=median(training), global_sec=median(samples["global"]),
                           patch_sec=median(samples["patch"]), direct_p_sec=median(samples["direct_p"]),
                           local_energy_sec=median(patch_energy), local_moment_sec=median(patch_moment),
                           local_energy_calls=claim["patch_energies"], local_moment_calls=claim["local_moments"],
                           newly_proved=claim["newly_proved"])
                if local_class.deferred_witness_stage is not None:
                    row.update(energy_flux_degree=local_class.energy_flux_degree,
                               energy_witness_degree=local_class.energy_witness_degree,
                               global_witness_after_degree=local_class.deferred_witness_stage)
                for i in range(repetitions):
                    row.update({f"order_r{i+1}": orders[i], f"train_r{i+1}": training[i],
                                f"energy_r{i+1}": patch_energy[i], f"moment_r{i+1}": patch_moment[i]})
                    for method in METHODS:
                        row[f"{method}_r{i+1}"] = samples[method][i]
                times.append(row)
                print(f"{load} k={k} {setting} tol={tol}: "
                      f"U={float(claim['upper_sq'])**0.5:.6g} "
                      f"patch/global/p={row['patch_sec']:.3f}/{row['global_sec']:.3f}/{row['direct_p_sec']:.3f}s",
                      flush=True)
    # All rows share a schema even though direct p and prediction diagnostics differ.
    fields = dict.fromkeys(key for row in states for key in row)
    write_rows(f"{prefix}_states.csv", [{key: row.get(key, "") for key in fields} for row in states])
    write_rows(f"{prefix}_cost.csv", times)
    write_rows(f"{prefix}_moments.csv", diagnostics)


def audit(prefix="phase3_stop"):
    originals = {(r["load"], F(r["kappa"]), r["setting"], F(r["tolerance"])): r
                 for r in read_csv("study_2d.csv")}
    references = {(r["load"], F(r["kappa"])): (F(r["energy_lower"]), F(r["energy_upper"]))
                  for r in read_csv("reference_2d.csv")}
    moment_refs = {(r["load"], F(r["kappa"]), int(r["j"])): (F(r["jump_lower"]), F(r["jump_upper"]))
                   for r in read_csv("reference_moments_2d.csv")}
    states = read_csv(f"{prefix}_states.csv")
    counts = Counter()
    limits = []
    for r in states:
        load, k, tol = r["load"], F(r["kappa"]), F(r["tolerance"])
        lo, hi = references[load, k]
        energy_lo, energy_hi = lo + F(r["primal_value"]), hi + F(r["primal_value"])
        lower, upper = F(r["lower_sq"]), F(r["upper_sq"])
        assert lower <= energy_lo <= energy_hi <= upper
        assert r["status"] == "certified" and upper <= tol**2
        if r["setting"] == "factor2":
            assert upper <= 4*lower
        if r["method"] == "global":
            old = originals[load, k, r["setting"], tol]
            assert F(old["upper_sq"]) == upper and F(old["lower_sq"]) == lower
            assert old["selected"] == r["selected"]
        if r["method"] == "patch":
            old = originals[load, k, r["setting"], tol]
            assert old["primal_value"] == r["primal_value"]
            if r["patch_upper_sq"]:
                patch_upper, patch_lower = F(r["patch_upper_sq"]), F(r["patch_lower_sq"])
                outside, input_gap = F(r["outside_floor_sq"]), F(r["patch_input_upper_sq"])
                assert patch_lower <= energy_lo <= energy_hi <= patch_upper
                assert 0 <= outside <= patch_upper <= input_gap
                assert outside + F(r["inside_gap_sq"]) == input_gap
                factor = r["setting"] == "factor2"
                stage5_upper = F(r["endpoint_background_upper_sq"]) if factor and r["stage"] == "5" else None
                limits.append(dict(load=load, kappa=k, setting=r["setting"], tolerance=tol,
                                   patch_stage=r["patch_stage"], incoming_sq=input_gap,
                                   exterior_floor_sq=outside, floor_frac=float(outside / input_gap),
                                   patch_upper_sq=patch_upper, patch_lower_sq=patch_lower,
                                   true_error_sq_lo=energy_lo, true_error_sq_hi=energy_hi,
                                   absolute_impossible_at_frozen_state=int(outside > tol**2),
                                   factor2_impossible_even_with_exact_error=int(outside > 4*energy_hi)
                                   if factor else "",
                                   factor2_impossible_with_patch_witness=int(outside > 4*patch_lower)
                                   if factor else "",
                                   p5_global_upper_sq=stage5_upper if stage5_upper is not None else "",
                                   p5_pass_using_patch_lower=int(stage5_upper <= 4*patch_lower)
                                   if stage5_upper is not None else "",
                                   even_exact_upper_fails_using_patch_lower=int(energy_lo > 4*patch_lower)
                                   if factor else ""))
        counts[r["method"], r["setting"]] += 1
    assert all(counts[m, "absolute"] == 24 and counts[m, "factor2"] == 12 for m in METHODS)
    diagnostics = read_csv(f"{prefix}_moments.csv")
    for r in diagnostics:
        lo, hi = moment_refs[r["load"], F(r["kappa"]), int(r["j"])]
        center, radius = F(r["center"]), F(r["radius_sq"])
        assert max(abs(lo-center), abs(hi-center))**2 <= radius
        if r["proved"] == "True":
            assert not lo <= F(r["current"]) <= hi
    times = read_csv(f"{prefix}_cost.csv")
    assert len(times) == 36
    for r in times:
        n = int(r["repeats"])
        for method in METHODS:
            assert float(r[method+"_sec"]) == median(float(r[f"{method}_r{i+1}"]) for i in range(n))
            if n == 3:
                assert sorted(r[f"order_r{i+1}"].split().index(method) for i in range(n)) == [0, 1, 2]
    write_rows(f"{prefix}_limits.csv", limits)
    print(f"Audited {len(states)} method decisions and {len(diagnostics)} local moment intervals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--profile", action="store_true", help="separate single cold timing per stage")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.profile:
        profile_stages()
    elif not args.audit_only:
        if args.repeats < 1:
            parser.error("repeats must be positive")
        benchmark(args.repeats)
    audit()
