"""Certified moments of the tangential flux jump on the vertical interface."""

from modal_core import (F, HALF, Mode, ONE, ZERO, Problem, affine, at, derivative,
                        legendre, moment, plus, primal_mode, primitive, scale)


def diagnose(problem, trial, correction, upper_sq, degrees):
    """Bound moments of [a*u_y], with right minus left as the jump convention.

    upper_sq must be a valid squared energy-error upper bound for this trial;
    it may come from any equilibrated flux. correction is the stream field
    whose flux jump is to be diagnosed and can be different from that flux.
    For rough traces the true moment is interpreted weakly through
    -(kappa-1)*integral(u_trace * test_derivative) with zero Dirichlet data.
    """
    upper_sq = F(upper_sq)
    if upper_sq < 0:
        raise ValueError("A squared error bound must be nonnegative")
    problem.validate_trial(trial)
    problem.validate_stream(correction)
    trace = ZERO
    for mode, coefficient in trial.items():
        trace = plus(trace, scale(mode.y, F(coefficient) * at(mode.left, 1)))
    flux_jump = ZERO
    for mode, coefficient in correction.items():
        # tau_y = 0 and (curl psi)_y = -d psi / dx. Physical d/dx = 2 d/dt.
        jump_derivative = 2 * (at(derivative(mode.right), 0) - at(derivative(mode.left), 1))
        flux_jump = plus(flux_jump, scale(mode.y, -F(coefficient) * jump_derivative))

    contrast_jump = problem.kappa - 1
    radius_factor = contrast_jump**2 * upper_sq / (2 * (1 + problem.kappa))
    output = []
    for j in degrees:
        test = legendre(j)
        test_derivative = derivative(test)
        center = -contrast_jump * moment(trace, test_derivative)
        current = moment(flux_jump, test)
        discrepancy = center - current
        radius_sq = radius_factor * moment(test_derivative, test_derivative)
        output.append(dict(j=j, true_jump_center=center, current_jump=current,
                           discrepancy=discrepancy, radius_sq=radius_sq,
                           certain_missing=discrepancy**2 > radius_sq,
                           definitely_nonzero=center**2 > radius_sq))
    return output


def check():
    """Exact manufactured comparison and an inexact temperature/flux test."""
    g = (F(0), F(1), F(-1))
    for k in (F(1, 10), F(1), F(10)):
        c, offset = (k + 3)/(2*(k+1)), (k-1)/(2*(k+1))
        left = affine((0, c, -1), 0, HALF)
        right = affine((offset, c, -1), HALF, HALF)
        problem = Problem(k, (Mode((2,), (2,), g),
                              Mode(scale(left, 2), scale(right, 2), ONE)))
        trial = {Mode(left, scale(right, 1/k), g): F(1)}
        h_left = scale(primitive(left), HALF)
        h_right = plus((at(h_left, 1),), scale(primitive(right), HALF))
        correct = {Mode(ONE, ONE, primitive(g)): c,
                   Mode(h_left, h_right, derivative(g)): F(-1)}
        exact_upper = problem.certificate_sq(trial, correct)
        assert exact_upper == 0
        # The sharp temperature bound is reused to interrogate a raw lift.
        for field in ({}, correct):
            for row in diagnose(problem, trial, field, exact_upper, range(5)):
                j = row["j"]
                target = offset * moment(derivative(g), legendre(j))
                assert row["true_jump_center"] == target
                assert row["current_jump"] == (target if field else 0)
                assert row["certain_missing"] == (not field and target != 0)
                assert row["definitely_nonzero"] == (target != 0)

        trial[primal_mode("hat", 0, 1)] = F(1, 7)
        partial = {m: z/2 for m, z in correct.items()}
        upper = problem.certificate_sq(trial, partial)
        for row in diagnose(problem, trial, partial, upper, range(5)):
            target = offset * moment(derivative(g), legendre(row["j"]))
            assert (target - row["true_jump_center"])**2 <= row["radius_sq"]
            assert not row["certain_missing"] or target != row["current_jump"]
            assert not row["definitely_nonzero"] or target != 0
    print("Validated jump moments on raw, partial and exact fluxes at three contrasts.")


if __name__ == "__main__":
    check()
