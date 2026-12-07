"""Audit recorded decisions against independent Fourier bounds and compare cost."""

import csv
from collections import defaultdict
from fractions import Fraction as F
from math import sqrt
from modal_core import Mode, Problem, legendre, primal_mode
from select_modes_2d import certify, load_family, read_candidate
from study_2d import CONTRASTS, HERE, LOADS, STRICT, write_rows
from surrogate_2d import train


def read_rows(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def case(row):
    return row["load"], F(row["kappa"]), F(row["tolerance"])


def decision(row):
    return case(row) + (row["setting"],)


def check_paths(rows, refs):
    paths = defaultdict(list)
    for step in read_rows("selection_path_2d.csv"):
        paths[decision(step)].append(step)
    for row in rows:
        steps = paths.pop(decision(row))
        previous = None
        offset = F(row["primal_value"])
        lo, hi = refs[case(row)[:2]]
        for i, s in enumerate(steps):
            up, low = F(s["upper_sq"]), F(s["lower_sq"])
            assert int(s["step"]) == i and low <= lo + offset <= hi + offset <= up
            if previous is not None:
                assert up <= previous
            scores = {int(j): F(x) for j, x in (t.split("=") for t in s["scores"].split())}
            if s["action"].startswith("add_"):
                j = int(s["action"].split("L")[1])
                assert previous - up == F(s["gain_sq"]) == scores[j]
                if row["setting"] != "p3_ascending":
                    assert scores[j] == max(scores.values())
            if s["action"] == "dictionary_stationary":
                assert scores and not any(scores.values())
            previous = up
        assert steps[-1]["lower_sq"] == row["lower_sq"] and steps[-1]["upper_sq"] == row["upper_sq"]
    assert not paths


def check_moments():
    targets = {(r["load"], F(r["kappa"]), int(r["j"])): (F(r["jump_lower"]), F(r["jump_upper"]))
               for r in read_rows("reference_moments_2d.csv")}
    rows = read_rows("selected_moments_2d.csv")
    count = 0
    for r in rows:
        lo, hi = targets[r["load"], F(r["kappa"]), int(r["j"])]
        center, current, radius = (F(r[k]) for k in ("true_jump_center", "current_jump", "radius_sq"))
        assert F(r["discrepancy"]) == center - current
        assert max((lo - center)**2, (hi - center)**2) <= radius
        certain = r["certain_missing"] == "True"
        assert certain == ((center - current)**2 > radius)
        if certain:
            assert not lo <= current <= hi
            count += 1
        nonzero = r["definitely_nonzero"] == "True"
        assert nonzero == (center**2 > radius)
        if nonzero:
            assert not lo <= 0 <= hi
    print(f"Fourier audit of {len(rows)} moment intervals; {count} proved discrepancies (includes controls)")


def check_baseline(filename, refs, expected):
    final = {}
    for r in read_rows(filename):
        k = case(r)
        lo, hi = refs[k[:2]]
        primal, dual, eta = (F(r[j]) for j in ("primal_score", "dual_energy", "eta_sq"))
        assert primal <= lo <= hi <= dual
        assert eta == dual - primal
        assert (int(r["passed"]) == 1) == (eta <= k[2]**2)
        if int(r["passed"]):
            assert k not in final
            final[k] = r
    assert set(final) == expected
    return final


def check_decisions():
    # The data-dependent rescue must work through the same path as an ordinary input.
    p = Problem(1, (Mode((1,), (1,), legendre(6)),))
    for tol, rescue, expected in ((F(3, 100), False, "undecided"),
                                  (F(3, 100), True, "certified"),
                                  (F(1, 200), True, "above_tolerance")):
        result = certify(p, {}, tol, max_degree=3, witness_degree=9, use_load_lift=rescue)
        assert result.status == expected and result.load_lift_dofs == int(rescue)
        assert result.upper_sq == (F(1, 4329) if rescue else F(1, 39))
    problem, trial, tol = read_candidate(HERE / "candidate_2d.json")
    supplied = certify(problem, trial, tol)
    assert supplied.status == "certified" and supplied.degrees == (1,)
    assert supplied.upper_sq == problem.certificate_sq(trial, supplied.correction)
    # Challenge the online pipeline with a genuinely non-Galerkin prediction.
    loads = load_family("split_y")
    p = Problem(10, loads)
    perturbed = train(loads).predict(10)
    w = primal_mode("hat", 0, 1)
    shift = F(1, 10)
    old_value = p.primal_value(perturbed)
    perturbed[w] += shift
    own_energy = shift**2 * p.inner(w, w)
    assert p.primal_value(perturbed) - old_value == own_energy
    rejected = certify(p, perturbed, STRICT)
    assert rejected.status == "above_tolerance" and rejected.lower_sq == own_energy > STRICT**2
    invalid = {Mode((1,), (1,), (1,)): F(1)}
    try:
        certify(Problem(1, load_family("constant")), invalid, tol)
    except ValueError as error:
        assert "trace" in str(error)
    else:
        raise AssertionError("Nonconforming prediction was accepted")


def main():
    expected = {(load, k, tol) for load in LOADS for k in CONTRASTS for tol in (F(3, 100), STRICT)}
    refs = {(r["load"], F(r["kappa"])): (F(r["energy_lower"]), F(r["energy_upper"]))
            for r in read_rows("reference_2d.csv")}
    rows = read_rows("study_2d.csv")
    absolute = {case(r): r for r in rows if r["setting"] == "absolute"}
    tight = {case(r): r for r in rows if r["setting"] == "factor2"}
    assert set(absolute) == expected and len(rows) == len({decision(r) for r in rows}) == 72
    for r in rows:
        u, l = F(r["upper_sq"]), F(r["lower_sq"])
        tol = F(r["tolerance"])
        if r["status"] == "certified":
            assert u <= tol**2
            if r["setting"] == "factor2":
                assert u <= 4*l
        elif r["status"] == "undecided":
            assert l <= tol**2 < u
        else:
            raise AssertionError(f"Unexpected status in this benchmark: {r['status']}")
    check_paths(rows, refs)
    check_moments()
    check_decisions()
    h = check_baseline("adaptive_fem_2d.csv", refs, expected)
    p = check_baseline("direct_p_fem_2d.csv", refs, expected)
    timing = {case(r): r for r in read_rows("timing_2d.csv")}
    assert set(timing) == expected
    comparison = []
    for k, r in absolute.items():
        lo, hi = refs[k[:2]]
        elo, ehi = lo + F(r["primal_value"]), hi + F(r["primal_value"])
        eta = F(r["upper_sq"])
        rt = tight.get(k)
        runtime = timing[k]
        assert F(runtime["online_eta_sq"]) == eta
        assert F(runtime["h_fem_eta_sq"]) == F(h[k]["eta_sq"])
        assert F(runtime["p_fem_eta_sq"]) == F(p[k]["eta_sq"])
        training = float(runtime["training_sec"])
        online = float(runtime["online_sec"])
        comparison.append(dict(load=k[0], kappa=k[1], tolerance=k[2], selected=r["selected"],
                               bulk_dofs=r["bulk_dofs"], true_error_sq_lower=elo, true_error_sq_upper=ehi,
                               true_error=sqrt(float(ehi)), upper=sqrt(float(eta)),
                               effectivity_lower=sqrt(float(eta/ehi)), effectivity_upper=sqrt(float(eta/elo)),
                               train_sec=training, prediction_and_cert_sec=online,
                               first_request_sec=training+online, h_fem_sec=runtime["h_fem_sec"],
                               h_cells=h[k]["cells"], h_true_error=sqrt(float(hi-F(h[k]["primal_score"]))),
                               p_fem_sec=runtime["p_fem_sec"], p_degree=p[k]["degree"],
                               p_true_error=sqrt(float(hi-F(p[k]["primal_score"]))),
                               factor2_selected=rt["selected"] if rt else "",
                               factor2_proved_ratio=sqrt(float(F(rt["upper_sq"])/F(rt["lower_sq"]))) if rt else "",
                               factor2_actual_ratio=sqrt(float(F(rt["upper_sq"])/elo)) if rt else "",
                               factor2_online_sec=rt["online_sec"] if rt else ""))
    write_rows("comparison_2d.csv", comparison)
    print("Verified 72 decisions, both FEM histories and the three operational counterexample exits.")


if __name__ == "__main__":
    main()
