"""Recheck richer interface-strip energy spaces on the fixed workload.

Use the same h=1/4 and degree-4 physical jump tests as phase3_stopping.py.
At the first failed global stage, try exactly one local flux (p=5) and residual
witness (p=6) pair. Reuse the stronger lower bound through global flux p=5.
The 78-direction full-domain witness is available if the joint tolerance and
factor requirement is still undecided. No Fourier information enters the decisions.
"""

import argparse
from fractions import Fraction as F
from time import perf_counter

from phase3_local import local_energy
from phase3_stopping import LocalChecks, audit, benchmark, profile_stages, read_csv, write_rows


PREFIX = "phase3_selective"


class SelectiveChecks(LocalChecks):
    energy_flux_degree = 5
    energy_witness_degree = 6
    deferred_witness_stage = 5

    def energy(self, problem, trial, corr, upper_sq):
        start = perf_counter()
        bounds = local_energy(problem, trial, corr, upper_sq, halfwidth=self.width,
                              degree=self.energy_flux_degree, witness_degree=self.energy_witness_degree)
        self.energy_sec += perf_counter() - start
        self.energy_calls += 1
        return bounds


def compare_stops():
    def case(row):
        return row["load"], row["kappa"], row["setting"], row["tolerance"]

    results = {(case(r), r["method"]): r for r in read_csv(f"{PREFIX}_states.csv")}
    comparisons = []
    for cost in read_csv(f"{PREFIX}_cost.csv"):
        key = case(cost)
        base, richer = results[key, "global"], results[key, "patch"]
        assert base["primal_value"] == richer["primal_value"]
        lower, upper = F(richer["lower_sq"]), F(richer["upper_sq"])
        skipped = int(base["global_witness"]) - int(richer["global_witness"])
        early = int(richer["stage"]) < int(base["stage"])
        if key[2] == "factor2":
            assert upper <= 4*lower and upper <= F(key[3])**2
            if skipped:
                assert lower == F(richer["patch_lower_sq"]) and int(richer["witness_dofs"]) < 78
        if richer["returned_at"] == "patch_energy":
            assert upper == F(richer["patch_upper_sq"]) and upper <= F(key[3])**2
        comparisons.append(dict(load=key[0], kappa=key[1], setting=key[2], tolerance=key[3],
                                earlier_stage=int(early), saved_global_witness=skipped,
                                global_stage=base["stage"], patch_stage=richer["stage"],
                                global_witness_dofs=base["witness_dofs"], hybrid_global_witness_dofs=richer["witness_dofs"],
                                patch_witness_dofs=richer["patch_primal_dofs"],
                                lower_sq=lower, upper_sq=upper, stopped_at=richer["returned_at"],
                                patch_lower_sq=richer["patch_lower_sq"], global_sec=cost["global_sec"],
                                patch_sec=cost["patch_sec"], direct_p_sec=cost["direct_p_sec"],
                                local_energy_sec=cost["local_energy_sec"], local_moment_sec=cost["local_moment_sec"]))
    assert len(comparisons) == 36
    write_rows(f"{PREFIX}_paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--profile", action="store_true", help="separate timing of individual stages")
    args = parser.parse_args()
    if args.profile:
        profile_stages(prefix=PREFIX, local_class=SelectiveChecks)
    elif not args.audit_only:
        benchmark(3, prefix=PREFIX, local_class=SelectiveChecks)
    audit(PREFIX)
    compare_stops()
