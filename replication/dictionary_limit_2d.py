"""Exact counterexample for zero-gain stopping, with a one-mode repair.

On the two-material unit square take v=0 and f=L_m(y), a shifted Legendre
polynomial of positive degree. The equilibrium lift tau=(-x L_m,0) has zero
dual right-hand side against every curl(psi) with y-degree at most m:
the y integral contains L_m times a polynomial of degree at most m-1.
Yet v=0 has nonzero energy error, as the primal witness below proves.

Write B_m(y)=integral_0^y L_m and psi=x B_m. With unit coefficient,
tau+curl(psi)=(0,-B_m) is the vertical equilibrium lift rho. Optimizing
that one coefficient by projection sharpens its certified norm further.
These two constructions require the known source but no solution.

With R=integral dx/a, I2=integral x^2 dx/a, the exact squared norms are
U_raw²=I2/(2m+1), U_rho²=R/[2(2m+1)(2m+3)(2m-1)]. This uses
B_m=(L_{m+1}-L_{m-1})/[2(2m+1)] and Legendre orthogonality.
Because E<=U_rho, U_raw/E >= sqrt(2 I2 (2m+3)(2m-1)/R).
Thus no degree-independent efficiency constant follows from zero gain.
"""

import csv
from pathlib import Path

from modal_core import F, HALF, ONE, Mode, Problem, Projection
from modal_core import bubble, legendre, multiply, stream_mode


def decision(lower_sq, upper_sq, tolerance):
    """Only issue a verdict backed by its corresponding provable bound."""
    if upper_sq <= tolerance**2:
        return "pass"
    if lower_sq > tolerance**2:
        return "reject"
    return "undecided"


def run(kappa, degree):
    kappa = F(kappa)
    f = Mode(ONE, ONE, legendre(degree))
    problem = Problem(kappa, (f,))
    # The constant stream has identically zero curl; omit it.
    dictionary = [stream_mode("global", i, j)
                  for i in range(4) for j in range(degree+1) if i or j]
    dictionary += [stream_mode("hinge", 1, j) for j in range(degree+1)]
    projection = Projection(lambda p, q: problem.inner(p, q, dual=True), problem.dual_rhs)
    assert all(projection.gain(mode) == 0 for mode in dictionary)
    # Zero RHS on each generator implies zero RHS on their entire span.
    raw = problem.certificate_sq({}, {})
    assert raw == (1+7/kappa)/(24*(2*degree+1))

    repair = Mode((0, HALF), (HALF, HALF), bubble(degree))  # x*B_m(y)
    vertical = problem.certificate_sq({}, {repair: F(1)})
    assert vertical == (1+1/kappa)/(4*(2*degree+1)*(2*degree+3)*(2*degree-1))
    gain = projection.add(repair)
    best = problem.certificate_sq({}, projection.coefficients())
    assert gain > 0 and raw-gain == best == raw*vertical/(raw+vertical)

    # A conforming primal test w=x(1-x)y(1-y)L_m detects that v=0 is
    # genuinely inaccurate for sufficiently strict prescribed tolerances.
    witness = Mode((0, HALF, F(-1, 4)), (F(1, 4), 0, F(-1, 4)),
                   multiply((0, 1, -1), legendre(degree)))
    problem.validate_trial({witness: F(1)})
    lower = problem.load(witness)**2/problem.inner(witness, witness)
    assert 0 < lower <= best <= vertical < raw

    tolerance, strict = F(3, 100), F(1, 200)
    return dict(kappa=kappa, degree=degree, scanned_modes=len(dictionary),
                maximum_initial_gain_sq=0, raw_upper_sq=raw, vertical_upper_sq=vertical,
                one_mode_optimal_upper_sq=best, gain_sq=gain, primal_lower_sq=lower,
                raw_effectivity_lower_sq=raw/vertical, tolerance=tolerance,
                raw_decision=decision(lower, raw, tolerance),
                vertical_decision=decision(lower, vertical, tolerance),
                optimal_decision=decision(lower, best, tolerance),
                strict_tolerance=strict, strict_decision=decision(lower, best, strict))


def main():
    rows = [run(kappa, degree) for kappa in (F(1, 10), F(1), F(10), F(100))
            for degree in (3, 6, 9, 12)]
    example = next(r for r in rows if r["kappa"] == 1 and r["degree"] == 6)
    assert example["raw_decision"] == "undecided"
    assert example["vertical_decision"] == example["optimal_decision"] == "pass"
    assert example["strict_decision"] == "reject"
    output = Path(__file__).with_name("dictionary_limit_2d.csv")
    with output.open("w", encoding="utf-8", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    print(f"Verified {len(rows)} zero-gain examples, one-mode repairs and primal bounds")


if __name__ == "__main__":
    main()
