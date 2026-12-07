"""Independent Fourier enclosures for right-minus-left tangential flux moments.

J_j = (kappa-1) integral_0^1 u_y(1/2,y) L_j(y) dy, with L_j the unnormalized
shifted Legendre polynomial. This is an after-the-fact audit for the three
specified loads. The adaptive algorithm does not call this module.

For k=n*pi, t=tanh(k/4), b=tanh(k/2), the nth interface-temperature sine
coefficient is T_n=(F_L+F_R)*t*b/((1+kappa)*k^2) (see reference_2d).
The differentiated trace is absolutely convergent since k*T_n=O(1/n^2).
Thus J_j=(kappa-1) sum k*T_n I_n(L_j), where I_n(P)=integral P(y)cos(ky)dy.
Two integrations by parts give

  I_n(P) = ((-1)^n P'(1)-P'(0)-I_n(P''))/k^2 .

The Legendre endpoint derivatives reduce each parity subseries to a finite
linear combination of positive sums of t*b/k^(2r+2). Each is bounded by
outward rational rounding and a positive integral-test tail bound.
"""

import csv
from fractions import Fraction as F
from functools import cache
from math import comb, factorial
from pathlib import Path

from reference_2d import LOADS, SCALE, TERMS, ceil_scaled, exp_minus_bounds
from reference_2d import floor_scaled, mode_amplitudes, outward, pi_bounds


MAX_DEGREE = 7


@cache
def spectral_powers(terms=TERMS, highest=MAX_DEGREE):
    # For r=1,2,... accumulate k^(-2r-2) times the hyperbolic factor.
    # Distinct parity groups allow different left/right source coefficients.
    if terms < 1 or highest < 1:
        raise ValueError("The cutoff and maximum degree must be positive")
    count = (highest+1)//2
    sums = [[[0, 0] for _ in range(count)] for _ in range(2)]
    pi_lo, pi_hi = pi_bounds()
    ratio_lo, ratio_hi = outward(exp_minus_bounds(pi_hi/2)[0], exp_minus_bounds(pi_lo/2)[1])
    q_lo = q_hi = F(1)
    for n in range(1, terms+1):
        q_lo, q_hi = outward(q_lo*ratio_lo, q_hi*ratio_hi)
        # t*b=(1-q)^2/(1+q^2), q=exp(-k/2), decreasing for 0<=q<=1.
        tb_lo = (1-q_hi)**2/(1+q_hi**2)
        tb_hi = (1-q_lo)**2/(1+q_lo**2)
        z2_lo, z2_hi = 1/(n*pi_hi)**2, 1/(n*pi_lo)**2
        value_lo, value_hi = tb_lo*z2_lo, tb_hi*z2_hi
        for cell in sums[n % 2]:
            value_lo *= z2_lo
            value_hi *= z2_hi
            cell[0] += floor_scaled(value_lo, SCALE)
            cell[1] += ceil_scaled(value_hi, SCALE)
    result = []
    for parity in sums:
        intervals = []
        for r, (lo, hi) in enumerate(parity, 1):
            power = 2*r+2
            # Include the full tail in each parity to avoid any parity approximation.
            tail = 1/(pi_lo**power * (power-1) * terms**(power-1))
            intervals.append(outward(F(lo, SCALE), F(hi, SCALE)+tail))
        result.append(tuple(intervals))
    return tuple(result)


def signed_multiple(factor, lo, hi):
    return (factor*lo, factor*hi) if factor >= 0 else (factor*hi, factor*lo)


def jump_bounds(kappa, load, j, terms=TERMS, highest=MAX_DEGREE):
    """Certified interval for J_j; independent of the prediction and flux space."""
    kappa = F(kappa)
    if kappa <= 0 or j < 0 or j > highest or load not in LOADS:
        raise ValueError("Invalid contrast, load name, or requested Legendre degree")
    if kappa == 1 or j == 0:
        return F(0), F(0)
    parity = j % 2
    left, right = mode_amplitudes(load, parity)
    factor = 4*(left+right)*(kappa-1)/(kappa+1)
    if factor == 0:
        return F(0), F(0)
    powers = spectral_powers(terms, highest)[parity]
    lo = hi = F(0)
    for r, d in enumerate(range(1, j+1, 2), 1):
        # L_j^(d)(0)=(-1)^(j-d) L_j^(d)(1). All other n-parities cancel.
        right_derivative = factorial(j+d)//(factorial(d)*factorial(j-d))
        derivative_difference = 2*(-1)**parity*right_derivative
        signed = factor*(-1)**(r-1)*derivative_difference
        term_lo, term_hi = signed_multiple(signed, *powers[r-1])
        lo += term_lo
        hi += term_hi
    return outward(lo, hi)


def decimal_endpoint(value, *, upper, places=18):
    # divmod on a signed integer would round negative values toward -infinity
    # a second time when formatting. Split the sign only after rounding.
    scale = 10**places
    integer = (ceil_scaled if upper else floor_scaled)(value, scale)
    whole, decimal = divmod(abs(integer), scale)
    return f"{'-' if integer < 0 else ''}{whole}.{decimal:0{places}d}"


def verify_endpoint_derivatives():
    for j in range(MAX_DEGREE+1):
        # Explicit monomial expansion is independent of the derivative formula.
        polynomial = [(-1)**(j-i)*comb(j, i)*comb(j+i, i) for i in range(j+1)]
        for d in range(1, j+1):
            polynomial = [i*c for i, c in enumerate(polynomial) if i]
            expected = factorial(j+d)//(factorial(d)*factorial(j-d))
            assert sum(polynomial) == expected
            assert polynomial[0] == (-1)**(j-d)*expected


def main():
    verify_endpoint_derivatives()
    rows = []
    for kappa in (F(1, 10), F(1), F(10), F(100)):
        for j in range(MAX_DEGREE+1):
            bounds = {}
            for load in LOADS:
                lo, hi = jump_bounds(kappa, load, j)
                assert lo <= hi and hi-lo < F(1, 10**10)
                neg_hi, neg_lo = jump_bounds(1/kappa, load, j)
                assert (lo, hi) == (-neg_lo, -neg_hi)
                text_lo = decimal_endpoint(lo, upper=False)
                text_hi = decimal_endpoint(hi, upper=True)
                assert F(text_lo) <= lo <= hi <= F(text_hi)
                bounds[load] = lo, hi
                rows.append((load, str(kappa), j, TERMS, text_lo, text_hi))
            # The interface trace depends on the sum of the two sided loads.
            # Split_y has exactly the averaged trace of the two full-square loads.
            lo, hi = bounds["split_y"]
            avg_lo = (bounds["constant"][0] + bounds["linear_y"][0])/2
            avg_hi = (bounds["constant"][1] + bounds["linear_y"][1])/2
            assert max(avg_lo, lo) <= min(avg_hi, hi)
    output = Path(__file__).with_name("reference_moments_2d.csv")
    with output.open("w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(("load", "kappa", "j", "sine_terms", "jump_lower", "jump_upper"))
        table.writerows(rows)
    print(f"Verified {len(rows)} tangential jump moment enclosures, wrote {output.name}")


if __name__ == "__main__":
    main()
