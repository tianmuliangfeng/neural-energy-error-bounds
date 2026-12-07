"""Exact tests of the compact goal pair, including its narrow-strip limitation."""

from modal_core import (F, HALF, ONE, Mode, Problem, affine, at, derivative, legendre,
                        moment, plus, primal_mode, primitive, scale)
from phase3_dual import _solve_strip, local_interval


def manufactured(kappa):
    """A nontrivial polynomial solution with continuous interface normal flux."""
    kappa = F(kappa)
    g = (F(0), F(1), F(-1))
    c = (kappa + 3)/(2*(kappa + 1))
    jump = (kappa - 1)/(2*(kappa + 1))
    left = affine((0, c, -1), 0, HALF)
    right = affine((jump, c, -1), HALF, HALF)
    problem = Problem(kappa, (Mode((2,), (2,), g), Mode(scale(left, 2), scale(right, 2), ONE)))
    exact = {Mode(left, scale(right, 1/kappa), g): F(1)}
    il = scale(primitive(left), HALF)
    ir = plus((at(il, 1),), scale(primitive(right), HALF))
    true_stream = {Mode(ONE, ONE, primitive(g)): c, Mode(il, ir, derivative(g)): F(-1)}
    assert problem.certificate_sq(exact, true_stream) == 0
    return problem, exact, true_stream, jump, g


def main():
    cases = 0
    for k in (F(1, 10), F(1), F(10)):
        problem, exact, stream, jump, shape = manufactured(k)
        trial = dict(exact)
        trial[primal_mode("hat", 0, 2)] = F(1, 9)
        partial = {phi: z/3 for phi, z in stream.items()}
        for v, corr in ((exact, stream), (exact, {}), (trial, stream), (trial, partial)):
            upper = problem.certificate_sq(v, corr)
            for j in (0, 1, 2, 3, 4):
                exact_target = jump * moment(derivative(shape), legendre(j))
                for h in (F(1, 8), F(1, 4)):
                    exact_local = local_interval(problem, v, corr, upper, j, halfwidth=h)
                    rounded = local_interval(problem, v, corr, upper, j, halfwidth=h, coefficient_bits=2)
                    assert exact_local["dual_gap_sq"] <= rounded["dual_gap_sq"]
                    for row in (exact_local, rounded):
                        assert (row["center"]-exact_target)**2 <= row["radius_sq"]
                        cases += 1
    for j in (1, 2, 3, 4):
        l = legendre(j)
        norm_l = moment(l, l)
        norm_g = moment(derivative(l), derivative(l))
        for h in (F(1, 64), F(1, 16), F(1, 8), F(1, 4), F(3, 8)):
            previous = None
            for degree in (1, 2, 3, 4):
                pair = _solve_strip(j, h, degree, None)
                assert norm_l/h - h*norm_g <= pair.gap_sq <= norm_l/h + h*norm_g/3
                if previous is not None:
                    assert pair.gap_sq <= previous
                previous = pair.gap_sq
    print(f"Verified {cases} moment enclosures and 80 exact strip-width/degree checks.")
    print("j=2: exact normalized dual gap squared at degree 3")
    for h in (F(1, 64), F(1, 8), F(1, 4)):
        print(f"  h={h}, gap_sq={float(_solve_strip(2, h, 3, None).gap_sq):.8g}")
    for bits in (None, 2, 0):
        print(f"  h=1/4, coefficient_bits={bits}, gap_sq={float(_solve_strip(2,F(1,4),3,bits).gap_sq):.8g}")


if __name__ == "__main__":
    main()
