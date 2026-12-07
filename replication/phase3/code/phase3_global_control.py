"""Paired one-step comparison for the previously undecided frozen moments.

A global flux-only order increase reuses the already available factorization;
the target of diagnosis is always the old reconstructed flux. Reference data
are used only in the final saturation and coverage audit.
"""

from fractions import Fraction as F
from statistics import median
from time import perf_counter_ns

from modal_core import Problem, Projection, clear_geometry_caches, stream_mode
from phase3_local import analyze, clear_local_caches
from phase3_replay import MAIN, frozen_events, read_rows
from select_modes_2d import smooth_space
from study_2d import write_rows


def paired(event, repeats=3):
    local_secs, global_secs = [], []
    for repeat in range(repeats):
        # Each method inherits its own pristine copy of the OLD background
        # algebra. Reconstruction of that already paid-for state is untimed.
        for method in (("global", "local") if repeat % 2 == 0 else ("local", "global")):
            clear_geometry_caches()
            clear_local_caches()
            problem = Problem(event.kappa, event.problem.loads)
            background = Projection(lambda x, y: problem.inner(x, y, dual=True), problem.dual_rhs)
            for mode in event.correction:
                background.add(mode)
            assert background.coefficients() == event.correction
            if method == "global":
                start = perf_counter_ns()
                prior = background.captured
                degree = event.stage + 1
                for mode in smooth_space(degree):
                    background.add(mode)
                for j in range(degree + 1):
                    background.add(stream_mode("hinge", 1, j))
                refined_sq = event.upper_sq - (background.captured - prior)
                rad_sq = event.old["radius_sq"] * refined_sq / event.upper_sq
                global_cert = event.old["discrepancy"]**2 > rad_sq
                global_secs.append((perf_counter_ns() - start) / 1e9)
                assert problem.certificate_sq(event.trial, background.coefficients()) == refined_sq
            else:
                start = perf_counter_ns()
                out = analyze(problem, event.trial, event.correction, event.upper_sq,
                              j=event.j, old=event.old, halfwidth=MAIN[0], degree=MAIN[1])
                local_secs.append((perf_counter_ns() - start) / 1e9)
    return dict(load=event.load, kappa=event.kappa, tolerance=event.tolerance, step=event.step,
                j=event.j, state_id=event.state_id, global_degree=degree, global_sq=refined_sq,
                global_radius_sq=rad_sq, global_confirmed=int(global_cert),
                local_center=out["patch_center"], local_radius_sq=out["patch_radius_sq"],
                local_confirmed=int(out["certain_missing"]), local_sec=median(local_secs),
                global_sec=median(global_secs), local_runs=" ".join(map(str, local_secs)),
                global_runs=" ".join(map(str, global_secs)))


def main():
    events = [e for e in frozen_events() if not e.old["certain_missing"]]
    rows = [paired(e) for e in events]
    # Audit only: even an optimal flux cannot reduce E(v)^2 below its true
    # value. Does the OLD trace inequality then still contain the old moment?
    refs = {(r["load"], F(r["kappa"])): F(r["energy_lower"]) for r in read_rows("reference_2d.csv")}
    jumps = {(r["load"], F(r["kappa"]), int(r["j"])): (F(r["jump_lower"]), F(r["jump_upper"]))
             for r in read_rows("reference_moments_2d.csv")}
    for e, row in zip(events, rows):
        error_floor = refs[e.load, e.kappa] + e.problem.primal_value(e.trial)
        radius_floor = e.old["radius_sq"] * error_floor / e.upper_sq
        cannot = e.old["discrepancy"]**2 <= radius_floor
        row.update(old_center=e.old["true_jump_center"], current_moment=e.old["current_jump"],
                   old_minimum_radius_lower_sq=radius_floor, old_trace_cannot_confirm=int(cannot))
        assert not (cannot and row["global_confirmed"])
        for end in jumps[e.load, e.kappa, e.j]:
            assert (end-e.old["true_jump_center"])**2 <= row["global_radius_sq"]
            assert (end-row["local_center"])**2 <= row["local_radius_sq"]
    assert len(rows) == 14
    write_rows("phase3_global_control.csv", rows)
    for method in ("local", "global"):
        count = sum(r[method+"_confirmed"] for r in rows)
        cost = sum(r[method+"_sec"] for r in rows)
        print(f"{method}: {count}/14, {cost:.4f} s total, {1000*cost/count:.2f} ms per new conclusion")
    print("Global trace inequality intrinsically inconclusive:",
          sum(r["old_trace_cannot_confirm"] for r in rows))


if __name__ == "__main__":
    main()
