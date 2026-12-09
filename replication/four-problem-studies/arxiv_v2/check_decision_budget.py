"""Exact regression cases for the decision-budget argument in Section 3."""
from fractions import Fraction as F

from baseline import activate


def main():
    activate()
    from completion_cert import norm_interval
    from phase5_certify import decision

    eps = F(3, 200)
    w = eps**2 / 16
    for square in (4*w/3, eps**2/2, eps**2-w, eps**2+2*w):
        for j in range(17):
            lower = square-j*w/16
            upper = lower+w
            stored = norm_interval(lower, upper, 0, 0, 0, 70)
            assert stored == (lower, upper)
            expected = "certified" if square < eps**2 else "above_tolerance"
            assert decision(*stored, eps) == expected
    # At equality the strict rejection test can fail.
    assert decision(eps**2, eps**2+w, eps) == "undecided"
    # An exact projected integral alone need not decide the physical error.
    square = (eps/2)**2
    low, high = norm_interval(square, square, 0, 0, eps/2, 70)
    assert high-low > w and decision(low, high, eps) == "undecided"
    print("Decision-budget boundary, equality and projected-load cases passed.")


if __name__ == "__main__":
    main()
