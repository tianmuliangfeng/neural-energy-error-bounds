"""Guaranteed tangential jump moments from a compact primal/dual strip pair.

Only the existing equilibrated flux and conforming candidate restricted to the
strip are used, together with its pre-existing GLOBAL hypercircle bound U.
No PDE reference solution, boundary values from a reference, or exterior-cell
integrals enter the construction. All decision quantities are Fractions.
"""

from dataclasses import dataclass
from functools import cache

from modal_core import (F, HALF, ZERO, ONE, Projection, affine, at, bubble, derivative,
                        legendre, moment, plus, primitive, scale)


def _terms(entries):
    """Group a separable polynomial sum by the polynomial in y."""
    grouped = {}
    for coefficient, x, y in entries:
        if coefficient and x != ZERO and y != ZERO:
            grouped[y] = plus(grouped.get(y, ZERO), scale(x, coefficient))
    return tuple((x, y) for y, x in grouped.items() if x != ZERO)


def _dot(x, y, field):
    return sum((moment(x, q) * moment(y, r) for q, r in field), F(0))


def _norm_terms(field):
    return sum((_dot(x, y, field) for x, y in field), F(0))


@dataclass(frozen=True)
class StripPair:
    px: tuple
    py: tuple
    zx: tuple
    zy: tuple
    gap_sq: F
    primal_dofs: int
    flux_dofs: int


@cache
def _solve_strip(j, h, degree, coefficient_bits):
    # Same local problem in both materials after reflection and multiplication
    # by (1-kappa)/(1+kappa). s goes from the artificial edge to the interface.
    L = legendre(j)
    g = derivative(L)

    def gram(p, q):
        x, y = p
        X, Y = q
        return (moment(derivative(x), derivative(X)) * moment(y, Y) / h
                + h * moment(x, X) * moment(derivative(y), derivative(Y)))

    primal = Projection(gram, lambda b: at(b[0], 1) * moment(g, b[1]))
    for i in range(degree):
        for k in range(1, degree):
            if k % 2 == j % 2:
                primal.add((primitive(legendre(i)), bubble(k)))

    # P0=(s*g,-L/h) is divergence-free, has inward-coordinate normal
    # component 0 at s=0 and g at s=1. Bubble stream corrections preserve both.
    s = (F(0), F(1))
    def stream_rhs(b):
        x, y = b
        return (-h * moment(s, x) * moment(g, derivative(y))
                - moment(ONE, derivative(x)) * moment(L, y) / h)

    flux = Projection(gram, stream_rhs)
    for i in range(1, degree):
        for k in range(j % 2, degree + 1, 2):
            flux.add((bubble(i), legendre(k)))

    def coefficients(solve):
        values = solve.coefficients()
        if coefficient_bits is not None:
            denom = 2**coefficient_bits
            values = {b: F(round(z * denom), denom) for b, z in values.items()}
        return values.items()

    z = coefficients(primal)
    psi = coefficients(flux)
    zx = _terms((v / h, derivative(x), y) for (x, y), v in z)
    zy = _terms((v, x, derivative(y)) for (x, y), v in z)
    px = _terms([(1, s, g)] + [(v, x, derivative(y)) for (x, y), v in psi])
    py = _terms([(-1 / h, ONE, L)] + [(-v / h, derivative(x), y) for (x, y), v in psi])
    dx = _terms([(1, x, y) for x, y in px] + [(-1, x, y) for x, y in zx])
    dy = _terms([(1, x, y) for x, y in py] + [(-1, x, y) for x, y in zy])
    gap = h * (_norm_terms(dx) + _norm_terms(dy))
    if coefficient_bits is None:
        norm0 = h/3 * moment(g, g) + moment(L, L)/h
        assert gap == norm0 - primal.captured - flux.captured
    return StripPair(px, py, zx, zy, gap, len(primal.modes), len(flux.modes))


@cache
def _restriction(x, right, h):
    # Global t ranges over [1-2h,1] (left) and [0,2h] (right). On both
    # strips s increases toward the common material edge.
    return affine(x, 2*h if right else 1-2*h, -2*h if right else 2*h)


def clear_patch_caches():
    _solve_strip.cache_clear()
    _restriction.cache_clear()


def strip_defect(problem, trial, correction, h):
    """Yield (right, a, sign, dx, dy); compact polynomials in inward s and y."""
    h = F(h)
    if not 0 < h <= HALF:
        raise ValueError("Require 0 < strip halfwidth <= 1/2")
    # Local residual flux D = sigma-a*grad(v), expressed in the inward
    # horizontal and upward vertical directions. All pairings below are on s,y.
    for right, a, sign in ((False, F(1), 1), (True, problem.kappa, -1)):
        rx, ry = [], []
        def restrict(mode):
            return _restriction(mode.right if right else mode.left, right, h)
        for mode in problem.tau:
            rx.append((sign, restrict(mode), mode.y))
        for mode, z in correction.items():
            if z:
                x = restrict(mode)
                rx.append((sign*z, x, derivative(mode.y)))
                ry.append((-sign*z/h, derivative(x), mode.y))
        for mode, z in trial.items():
            if z:
                x = restrict(mode)
                rx.append((-a*z/h, derivative(x), mode.y))
                ry.append((-a*z, x, derivative(mode.y)))
        yield right, a, sign, _terms(rx), _terms(ry)


def local_interval(problem, trial, correction, upper_sq, j, halfwidth=F(1, 4), degree=3,
                   coefficient_bits=None):
    """Enclose J_j using the CURRENT flux and its squared hypercircle gap.

    upper_sq must upper-bound the squared constitutive defect of this very
    pair (v,sigma), not merely E(v)^2 from some different flux. Geometry and
    approximation caches are safe to reuse across loads. halfwidth is the
    physical width of the patch on each side. Optional quantization of both
    local coefficient vectors exercises inexact-solve robustness.
    """
    h, upper_sq = F(halfwidth), F(upper_sq)
    if not 0 < h <= HALF or degree < 1 or j < 0 or upper_sq < 0:
        raise ValueError("Require 0<h<=1/2, degree>=1, j>=0, and a nonnegative hypercircle bound")
    if coefficient_bits is not None and (not isinstance(coefficient_bits, int) or coefficient_bits < 0):
        raise ValueError("Use a nonnegative integer or None for coefficient_bits")
    k = problem.kappa
    if k == 1 or j == 0:
        return dict(center=F(0), radius_sq=F(0), dual_gap_sq=F(0), primal_residual=F(0),
                    midpoint_term=F(0), primal_dofs=0, flux_dofs=0, halfwidth=h, degree=degree)
    pair = _solve_strip(j, h, degree, coefficient_bits)
    g = derivative(legendre(j))
    center0 = (1-k) * sum(z * at(mode.left, 1) * moment(mode.y, g)
                           for mode, z in trial.items() if z)
    with_z = with_p = F(0)
    for _, _, _, dx, dy in strip_defect(problem, trial, correction, h):
        with_z += sum((_dot(x, y, pair.zx) for x, y in dx), F(0))
        with_z += sum((_dot(x, y, pair.zy) for x, y in dy), F(0))
        with_p += sum((_dot(x, y, pair.px) for x, y in dx), F(0))
        with_p += sum((_dot(x, y, pair.py) for x, y in dy), F(0))
    amplitude = (1-k)/(1+k)
    primal_residual = h * amplitude * with_z
    midpoint_term = h * amplitude * (with_p - with_z)/2
    dual_gap = (1+k) * amplitude**2 * pair.gap_sq
    return dict(center=center0+primal_residual+midpoint_term, radius_sq=upper_sq*dual_gap/4,
                dual_gap_sq=dual_gap, primal_residual=primal_residual, midpoint_term=midpoint_term,
                halfwidth=h, degree=degree, primal_dofs=pair.primal_dofs, flux_dofs=pair.flux_dofs)
