"""Replay the recorded pre-selection states, benchmark local diagnostics, then audit.

The replay and local calculation read no exact-solution data. Fourier enclosures
are opened only in audit_rows(), after all online decisions have been recorded.
"""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor, sqrt
from statistics import median
from time import perf_counter_ns

from interface_moments_2d import diagnose
from modal_core import Problem, clear_geometry_caches
from select_modes_2d import certify, load_family
from study_2d import CONTRASTS, HERE, LOADS, STRICT, write_rows
from surrogate_2d import train


MAIN = (F(1, 4), 4)
CONFIGS = (MAIN, (F(1, 8), 4), (F(3, 8), 4), (F(1, 4), 2), (F(1, 4), 6))


def read_rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def case(row):
    return row["load"], F(row["kappa"]), F(row["tolerance"])


def field_record(field):
    """Stable encoding, including exact coefficients, independent of dict order."""
    return tuple(sorted((m.left, m.right, m.y, F(z)) for m, z in field.items() if z))


def fingerprint(problem, trial, correction, upper_sq, j):
    loads = tuple(sorted((m.left, m.right, m.y) for m in problem.loads))
    record = (problem.kappa, loads, field_record(trial), field_record(correction), upper_sq, j)
    return hashlib.sha256(repr(record).encode("ascii")).hexdigest()


@dataclass
class Event:
    load: str
    kappa: F
    tolerance: F
    step: int
    stage: int
    j: int
    problem: Problem
    trial: dict
    correction: dict
    upper_sq: F
    old: dict
    state_id: str


def frozen_events():
    paths, targets = defaultdict(list), defaultdict(list)
    for row in read_rows("selection_path_2d.csv"):
        if row["setting"] == "absolute":
            paths[case(row)].append(row)
    for row in read_rows("selected_moments_2d.csv"):
        if row["setting"] == "absolute" and row["when"] == "before_add":
            targets[case(row)].append(row)
    events = []
    for name in LOADS:
        loads = load_family(name)
        model = train(loads)
        for k in CONTRASTS:
            for tol in (F(3, 100), STRICT):
                todo = list(targets.pop((name, k, tol), []))
                history = paths.pop((name, k, tol))

                def capture(problem, trial, correction, upper_sq, *, stage, j, old):
                    target = todo.pop(0)
                    step = int(target["step"])
                    assert stage == int(target["stage"]) and j == int(target["j"])
                    assert all(str(value) == target[key] for key, value in old.items())
                    assert upper_sq == F(history[step-1]["upper_sq"])
                    assert upper_sq == problem.certificate_sq(trial, correction)
                    state_id = fingerprint(problem, trial, correction, upper_sq, j)
                    events.append(Event(name, k, tol, step, stage, j, problem, dict(trial),
                                        dict(correction), upper_sq, dict(old), state_id))

                result = certify(Problem(k, loads), model.predict(k), tol, before_mode=capture)
                assert not todo and result.status == "certified"
                assert len(result.trace) == len(history)
                for step, (actual, target) in enumerate(zip(result.trace, history)):
                    assert int(target["step"]) == step
                    for key in ("stage", "action", "gain_sq", "upper_sq", "lower_sq"):
                        assert str(actual[key]) == target[key]
                    score_text = " ".join(f"{j}={x}" for j, x in actual["scores"])
                    assert target["scores"] == score_text
    assert not paths and not targets
    assert len(events) == 23 and sum(e.old["certain_missing"] for e in events) == 9
    return events


def timed(operation, reset, repeats):
    times = []
    first = None
    for _ in range(repeats):
        reset()
        start = perf_counter_ns()
        value = operation()
        times.append((perf_counter_ns() - start) * 1e-9)
        if first is None:
            first = value
        assert value == first
    return first, median(times), " ".join(f"{t:.9f}" for t in times)


def bounds(center, radius_sq):
    radial = sqrt(float(radius_sq))
    return float(center) - radial, float(center) + radial


def evaluate(events, repeats, configs=CONFIGS):
    from phase3_local import analyze, clear_local_caches

    def cold():
        clear_geometry_caches()
        clear_local_caches()

    counts = Counter(e.state_id for e in events)
    rows = []
    seen = set()
    for event in events:
        p, v, c, upper, old = event.problem, event.trial, event.correction, event.upper_sq, event.old
        old_again, old_time, old_samples = timed(
            lambda: diagnose(p, v, c, upper, [event.j])[0], cold, repeats)
        assert old_again == old
        old_center, old_r2 = old["true_jump_center"], old["radius_sq"]
        old_lo, old_hi = bounds(old_center, old_r2)
        first_occurrence = event.state_id not in seen
        seen.add(event.state_id)
        for halfwidth, degree in configs:
            def local():
                return analyze(p, v, c, upper, j=event.j, old=old,
                               halfwidth=halfwidth, degree=degree)
            # Independent cold diagnostic requests. The original upper bound,
            # state and old jump diagnostic are already in hand before the timer.
            local_repeats = repeats if (halfwidth, degree) == MAIN else 1
            answer, elapsed, samples = timed(local, cold, local_repeats)
            center, r2 = F(answer["patch_center"]), F(answer["patch_radius_sq"])
            assert r2 >= 0
            current = old["current_jump"]
            new_cert = (center - current)**2 > r2
            lo, hi = bounds(center, r2)
            old_cert = old["certain_missing"]
            combined_cert = new_cert or old_cert
            assert answer["patch_missing"] == new_cert and answer["certain_missing"] == combined_cert
            overlap = max(0.0, min(hi, old_hi) - max(lo, old_lo))
            row = dict(load=event.load, kappa=event.kappa, tolerance=event.tolerance,
                       step=event.step, stage=event.stage, j=event.j, state_id=event.state_id,
                       state_occurrences=counts[event.state_id], first_occurrence=int(first_occurrence),
                       halfwidth=halfwidth, degree=degree,
                       upper_sq=upper, current_jump=current, old_center=old_center,
                       old_radius_sq=old_r2, local_center=center, local_radius_sq=r2,
                       old_width=old_hi-old_lo, local_width=hi-lo, intersection_width=overlap,
                       narrower_center=answer["center"], narrower_radius_sq=answer["radius_sq"],
                       dual_gap_sq=answer["dual_gap_sq"], primal_patch_dofs=answer["primal_dofs"],
                       dual_patch_dofs=answer["flux_dofs"],
                       old_certain=int(old_cert), local_certain=int(new_cert),
                       combined_certain=int(combined_cert), newly_certain=int(combined_cert and not old_cert),
                       repeats=local_repeats, old_repeats=repeats, old_diagnostic_sec=old_time,
                       incremental_sec=elapsed, gated_extra_sec=0 if old_cert else elapsed,
                       old_raw_seconds=old_samples, incremental_raw_seconds=samples)
            rows.append(row)
    return rows


def summarize(rows):
    """Additional cold diagnostic time under the old-undecided-only gate."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["halfwidth"], row["degree"]].append(row)
    summaries = []
    for (halfwidth, degree), group in groups.items():
        for count_as in ("events", "distinct_states"):
            chosen = group if count_as == "events" else [r for r in group if r["first_occurrence"]]
            unresolved = [r for r in chosen if not r["old_certain"]]
            successes = sum(r["newly_certain"] for r in unresolved)
            cost = sum(r["incremental_sec"] for r in unresolved)
            summaries.append(dict(halfwidth=halfwidth, degree=degree, population=count_as,
                                  count=len(chosen), old_unresolved=len(unresolved),
                                  new_confirmations=successes, remaining=len(unresolved)-successes,
                                  old_diagnostic_total_sec=sum(r["old_diagnostic_sec"] for r in chosen),
                                  gated_extra_total_sec=cost,
                                  extra_sec_per_new_confirmation=cost/successes if successes else "",
                                  local_repeats=chosen[0]["repeats"]))
    return summaries


def audit_rows(rows):
    reference = {(r["load"], F(r["kappa"]), int(r["j"])):
                 (F(r["jump_lower"]), F(r["jump_upper"])) for r in read_rows("reference_moments_2d.csv")}
    for row in rows:
        lo, hi = reference[row["load"], F(row["kappa"]), int(row["j"])]
        for which in ("old", "local"):
            center, r2 = F(row[f"{which}_center"]), F(row[f"{which}_radius_sq"])
            assert max((lo-center)**2, (hi-center)**2) <= r2
            current = F(row["current_jump"])
            cert = (center-current)**2 > r2
            assert int(row[f"{which}_certain"]) == int(cert)
            if cert:
                assert not lo <= current <= hi
        center, r2 = F(row["narrower_center"]), F(row["narrower_radius_sq"])
        assert max((lo-center)**2, (hi-center)**2) <= r2
        row.update(audit_jump_lower=lo, audit_jump_upper=hi)


def harmonic_floor(kappa, j, halfwidth):
    """Lower bound on every strip dual *squared* gap, independent of local degree.

    For W_n=cosh(k(h-s)) sin(ky), k=n*pi, compact test potentials Z satisfy
    (grad Z,grad W_n)=0. A feasible flux P satisfies (P,grad W_n)=g_n/2 by
    its patch normal traces, g_n=2 integral L'_j sin(ky). Orthogonality of
    these W_n and ||grad W_n||²=k*sinh(2kh)/4 give the finite Bessel sum.
    Only universal pi and exponential enclosures are used; no solution or
    Fourier reference values enter this post-run limit calculation.
    """
    from modal_core import at, derivative, legendre
    from reference_2d import exp_minus_bounds, pi_bounds

    pi_lo, pi_hi = pi_bounds()
    units = 10**18
    base_lo = F(floor(exp_minus_bounds(pi_hi/8)[0] * units), units)
    bound = F(0)
    for n in (2, 4):
        inv_lo, inv_hi = 1/(n*pi_hi), 1/(n*pi_lo)
        polynomial = legendre(j)
        slope_lo = slope_hi = F(0)
        for r, d in enumerate(range(1, j+1, 2), 1):
            polynomial = derivative(polynomial) if r == 1 else derivative(derivative(polynomial))
            factor = -2*(-1)**(r-1)*((-1)**n*at(polynomial, 1)-at(polynomial, 0))
            values = (factor*inv_lo**d, factor*inv_hi**d)
            slope_lo += min(values)
            slope_hi += max(values)
        min_sq = F(0) if slope_lo <= 0 <= slope_hi else min(slope_lo**2, slope_hi**2)
        exponent = 16*n*halfwidth
        assert exponent.denominator == 1
        q_lo = base_lo ** int(exponent)
        bound += min_sq * 2*q_lo*inv_lo / (1-q_lo*q_lo)
    bound *= (kappa-1)**2/(kappa+1)
    return F(floor(bound * units), units)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true", help="validate archived paths and exit")
    parser.add_argument("--hard-cases", action="store_true",
                        help="sweep the two previously undecided degree-4 moments on a fixed parameter grid")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    events = frozen_events()
    distinct = len({e.state_id for e in events})
    print(f"Replayed 23 recorded pre-add events, 9 originally confirmed; {distinct} distinct states.")
    if args.replay_only:
        return
    if args.hard_cases:
        # Recompute the Q6 certificates without opening any previous audit table.
        unresolved = [event for event in events if not event.old["certain_missing"]]
        screening = evaluate(unresolved, 1, configs=[(MAIN[0], 6)])
        hard = {row["state_id"] for row in screening if not row["combined_certain"]}
        chosen = [event for event in events if event.state_id in hard]
        assert len(chosen) == len(hard) == 2 and all(e.j == 4 for e in chosen)
        grid = [(h, p) for h in (F(1, 4), F(3, 8), F(7, 16)) for p in (8, 10, 12)]
        rows = evaluate(chosen, 1, configs=grid)
        audit_rows(rows)
        for row in rows:
            dual_floor = harmonic_floor(row["kappa"], row["j"], row["halfwidth"])
            radius_floor = dual_floor * row["upper_sq"] / 4
            assert 0 < dual_floor <= row["dual_gap_sq"]
            assert radius_floor <= row["local_radius_sq"]
            row.update(dual_gap_floor_sq=dual_floor, radius_floor_sq=radius_floor)
        write_rows("phase3_hard_cases.csv", rows)
        print(f"Exploratory audit passed for {len(rows)} individually cold patch solves.")
        return
    rows = evaluate(events, args.repeats)
    audit_rows(rows)
    main_rows = [r for r in rows if (r["halfwidth"], r["degree"]) == MAIN]
    write_rows("phase3_events.csv", main_rows)
    write_rows("phase3_sensitivity.csv", rows)
    write_rows("phase3_replay_cost.csv", summarize(rows))
    n = sum(r["newly_certain"] for r in main_rows)
    print(f"Fourier audit passed for {len(rows)} local and old intervals; {n}/14 newly confirmed.")


if __name__ == "__main__":
    main()
