"""Build one reader-facing record per material/load after the timed runs."""

import csv
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from statistics import median

from phase4_audit import check_frozen
from reference_2d import decimal_text, energy_bounds


HERE = Path(__file__).resolve().parent


def rows(file):
    with (HERE / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main(mirror=False):
    if mirror:
        from phase4_mirror_audit import check_frozen as second_lock
        lock = second_lock()
    else:
        lock = check_frozen()
    old = {(r["load"], F(r["kappa"])): r["saved_global_witness"]
           for r in rows("phase3_selective_paired.csv") if r["setting"] == "factor2"}
    records = []
    for dataset in (("holdout",) if mirror else ("dev", "holdout")):
        prefix = "phase4_mirror_bench" if mirror else "phase4_bench"
        runs = rows(f"{prefix}_{dataset}_runs.csv")
        keys = sorted({(r["load"], F(r["kappa"])) for r in runs})
        for load, k in keys:
            matches = [r for r in runs if r["load"] == load and F(r["kappa"]) == k]
            candidates = [r for r in matches if r["method"] == "candidate"]
            candidate = candidates[0]
            assert all(c["status"] == candidate["status"] and c["route"] == candidate["route"]
                       and c["upper_sq"] == candidate["upper_sq"] and c["lower_sq"] == candidate["lower_sq"]
                       for c in candidates)
            low, up = F(candidate["lower_sq"]), F(candidate["upper_sq"])
            value = F(candidate["primal_value"])
            reference = [energy+value for energy in energy_bounds(k,load)]
            assert low <= reference[0] <= reference[1] <= up
            if dataset == "holdout":
                assert all(r["lock_sha256"] == lock for r in matches)
            report = dict(dataset=dataset, load=load, kappa=k, phase3_saved_witness=old.get((load,k),""),
                          status=candidate["status"], route=candidate["route"],
                          lower_sq=low, upper_sq=up, lower=sqrt(low), upper=sqrt(up),
                          upper_over_lower=sqrt(up/low) if low else "",
                          fourier_error_sq_lower=decimal_text(reference[0]),
                          fourier_error_sq_upper=decimal_text(reference[1],upper=True),
                          screened_lower_sq=candidate.get("candidate_screened_lower_sq",""),
                          screened_upper_sq=candidate.get("candidate_screened_upper_sq",""),
                          target_sq=candidate.get("candidate_target_sq",""),
                          global_modes=candidate.get("candidate_global_modes",""),
                          local_modes=candidate.get("candidate_local_modes",""))
            for regime in ("single","batch","reuse"):
                for method in ("candidate","global","global_lean","direct_p"):
                    report[regime+"_"+method+"_sec"] = median(float(r["total_sec"]) for r in matches
                                                             if r["regime"]==regime and r["method"]==method)
            records.append(report)
    output = HERE/("phase4_mirror_cases.csv" if mirror else "phase4_cases.csv")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} cases with rational certificates and outward reference enclosures.")


def better_prediction():
    """A fixed-order compliance lower bound can vanish for an improved field."""
    from modal_core import Problem, trial_basis
    from phase4_core import bounds, prepare
    from phase4_mirror_solver import certify_prediction
    from select_modes_2d import load_family
    from surrogate_2d import ritz_label

    k, tol = F(10), F(3, 200)
    load = load_family("split_y")
    problem = Problem(k, load)
    trial = ritz_label(k, load, trial_basis(6))
    checks = [bounds(problem,trial,prepare(q)) for q in (6,7,8)]
    online = certify_prediction(problem,trial,tol)
    compliance = energy_bounds(k,"split_y")
    for r in [*checks,online]:
        lo, hi = [s+r["primal_value"] for s in compliance]
        assert r["lower_sq"] <= lo <= hi <= r["upper_sq"]
    assert checks[0]["lower_sq"] == 0 < checks[0]["upper_sq"]
    assert [r["upper_sq"] <= 4*r["lower_sq"] for r in checks] == [False,False,True]
    assert online["status"] == "certified" and online["upper_sq"] <= tol*tol
    for q, r in zip((6,7,8),checks):
        print(f"Q{q}: D={sqrt(r['lower_sq']):.9g}, U={sqrt(r['upper_sq']):.9g}")
    print(f"online={online['route']}, Fourier error approximately {sqrt(hi):.9g}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boundary", action="store_true", help="test a more accurate external prediction")
    mode.add_argument("--mirror", action="store_true", help="summarize the second independent test")
    args = parser.parse_args()
    if args.boundary:
        better_prediction()
    else:
        main(args.mirror)
