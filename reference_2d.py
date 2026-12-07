"""Independent, outward-rounded Fourier reference for the two-material square.

Domain (0,1)^2, homogeneous Dirichlet data, a=1 left of x=1/2 and kappa
on the right. The loads are 1 ("constant"), 2y ("linear_y"), and 1 on
the left with 2y on the right ("split_y").
energy_bounds returns rigorous Fraction endpoints for S=(f,u). For any
conforming prediction v, E(v)^2 lies in [S_lo,S_hi] + a(v,v)-2(f,v).
Only use this routine for post-run validation.

Write F_L,F_R for the nth sine coefficients of the load on the two half
squares. With k=n*pi, t=tanh(k/4) and b=tanh(k/2), the modal contribution is

  ((F_L²+F_R²/kappa)*(1/2-2*t/k)+(F_L+F_R)²*t²*b/((1+kappa)*k))/(2*k²).

On either half, write distance s from the outer boundary and let U be the
common interface value. The modal solution is F_i/(a_i*k^2) times
1-cosh(k*(s-1/4))/cosh(k/4), plus U*sinh(k*s)/sinh(k/2).
Matching normal fluxes gives U=(F_L+F_R)*t*b/(k²*(1+kappa)). Integrating
each piece against F_i/2 and summing gives the formula above.

Modal coercivity bounds the tail by using only the transverse derivative:
E_n <= integral(F²/a)/(2*k²). For all three loads |F_i|<=4/k,
so sum_{n>N} E_n <= 4*(1+1/kappa)/(3*pi^4*N^3).
"""

import csv
from fractions import Fraction as F
from functools import cache
from pathlib import Path


SCALE = 10**32
TERMS = 8192
LOADS = ("constant", "linear_y", "split_y")


def mode_amplitudes(load, odd):
    """Return left and right sine coefficients, in units of 4/(n*pi)."""
    if load not in LOADS:
        raise ValueError(f"load must be one of {LOADS}")
    if odd:
        return 1, 1
    return -int(load == "linear_y"), -int(load != "constant")


def floor_scaled(value, scale):
    return value.numerator * scale // value.denominator


def ceil_scaled(value, scale):
    return -floor_scaled(-value, scale)


def outward(lo, hi):
    return F(floor_scaled(lo, SCALE), SCALE), F(ceil_scaled(hi, SCALE), SCALE)


def arctan_reciprocal(denominator):
    # Two adjacent alternating partial sums bracket atan(1/denominator).
    x = F(1, denominator)
    power = x
    value = F(0)
    for j in range(40):
        value += power / (2*j+1)
        power *= -x*x
    return value, value + power / 81


@cache
def pi_bounds():
    a_lo, a_hi = arctan_reciprocal(5)
    b_lo, b_hi = arctan_reciprocal(239)
    return outward(16*a_lo - 4*b_hi, 16*a_hi - 4*b_lo)


def exp_minus_bounds(x):
    # For 0 < x < 2 the terms decrease from index 1. The sums through
    # indices 48 and 49 enclose exp(-x) by the alternating remainder.
    assert 0 < x < 2
    term = value = F(1)
    for j in range(1, 49):
        term *= -x/j
        value += term
    return value - term*x/49, value


@cache
def mode_sums(terms):
    """Material-independent enclosures, accumulated by sine-mode parity."""
    if not isinstance(terms, int) or terms < 1:
        raise ValueError("terms must be a positive integer")
    pi_lo, pi_hi = pi_bounds()
    r_lo, r_hi = outward(exp_minus_bounds(pi_hi/2)[0], exp_minus_bounds(pi_lo/2)[1])
    q_lo = q_hi = F(1)
    sums = [[0, 0, 0, 0] for _ in range(2)]
    for n in range(1, terms+1):
        q_lo, q_hi = outward(q_lo*r_lo, q_hi*r_hi)
        # q=exp(-n*pi/2); both hyperbolic tangents decrease with q.
        t_lo, t_hi = (1-q_hi)/(1+q_hi), (1-q_lo)/(1+q_lo)
        b_lo, b_hi = (1-q_hi*q_hi)/(1+q_hi*q_hi), (1-q_lo*q_lo)/(1+q_lo*q_lo)
        z_lo, z_hi = 1/(n*pi_hi), 1/(n*pi_lo)
        s_lo = F(1, 2) - 2*t_hi*z_hi
        s_hi = F(1, 2) - 2*t_lo*z_lo
        assert s_lo > 0
        row = sums[n % 2]
        row[0] += floor_scaled(8*z_lo**4*s_lo, SCALE)
        row[1] += ceil_scaled(8*z_hi**4*s_hi, SCALE)
        row[2] += floor_scaled(8*z_lo**5*t_lo**2*b_lo, SCALE)
        row[3] += ceil_scaled(8*z_hi**5*t_hi**2*b_hi, SCALE)
    return tuple(tuple(F(s, SCALE) for s in subtotal) for subtotal in sums)


def energy_bounds(kappa, load="constant", terms=TERMS, *, reflect_load=False):
    """Bracket (f,u); optionally reflect the prescribed source about x=1/2."""
    kappa = F(kappa)
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    lo = hi = F(0)
    for odd, sums in enumerate(mode_sums(terms)):
        left, right = mode_amplitudes(load, odd)
        if reflect_load:
            left, right = right, left
        weight = left**2 + right**2/kappa
        cross = (left+right)**2/(1+kappa)
        lo += weight*sums[0] + cross*sums[2]
        hi += weight*sums[1] + cross*sums[3]
    tail = 4*(1+1/kappa) / (3*pi_bounds()[0]**4*terms**3)
    hi += tail
    return outward(lo, hi)


def homogeneous_check(load, cutoff=96):
    """Independent full-square double sine series for kappa=1."""
    low = high = 0
    for m in range(1, cutoff+1):
        cos_mid = (1, 0, -1, 0)[m % 4]
        parity = (-1)**m
        for n in range(1, cutoff+1):
            # Normalized double-sine coefficient 4*A/(m*n*pi^2).
            left, right = mode_amplitudes(load, n % 2)
            amplitude = (1-cos_mid)*left + (cos_mid-parity)*right
            assert abs(amplitude) <= 2
            term = F(amplitude**2, m*m*n*n*(m*m+n*n))
            low += floor_scaled(term, SCALE)
            high += ceil_scaled(term, SCALE)
    # For each omitted index use sum_{j>M} j^-4 <= 1/(3M^3)
    # and sum_{j>=1} j^-2 < 2. Cover both omitted strips by a union.
    pi_lo, pi_hi = pi_bounds()
    lower = 16 * F(low, SCALE) / pi_hi**6
    upper = 16 * (F(high, SCALE) + F(16, 3*cutoff**3)) / pi_lo**6
    return lower, upper


def decimal_text(value, *, upper=False, places=18):
    scale = 10**places
    integer = (ceil_scaled if upper else floor_scaled)(value, scale)
    whole, remainder = divmod(integer, scale)
    return f"{whole}.{remainder:0{places}d}"


def main():
    rows = []
    for load in LOADS:
        check_lo, check_hi = homogeneous_check(load)
        for kappa in (F(1, 10), F(1), F(10), F(100)):
            lo, hi = energy_bounds(kappa, load)
            assert 0 < lo < hi and hi-lo < F(3, 10**13)
            if kappa == 1:
                assert check_lo <= lo <= hi <= check_hi
            # Reflection about x=1/2 swaps the two materials, and uniform
            # coefficient rescaling multiplies the compliance inversely.
            rev_lo, rev_hi = energy_bounds(1/kappa, load, reflect_load=True)
            assert max(lo, rev_lo/kappa) <= min(hi, rev_hi/kappa)
            rows.append((load, str(kappa), TERMS, decimal_text(lo), decimal_text(hi, upper=True)))
    path = Path(__file__).with_name("reference_2d.csv")
    with path.open("w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(("load", "kappa", "sine_terms", "energy_lower", "energy_upper"))
        table.writerows(rows)
    print(f"Verified {len(rows)} reference enclosures ({TERMS} sine indices), {path.name}")


if __name__ == "__main__":
    main()
