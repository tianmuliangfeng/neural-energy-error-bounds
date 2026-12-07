"""Local goal-oriented output bounds and local corrections for the global energy.

Only the old state and its original constitutive gap are accepted. In particular
an upper bound obtained using a different flux should not be supplied as upper_sq.
"""

from functools import cache

from modal_core import (F, HALF, ZERO, Mode, Projection, bubble, derivative,
                        legendre, moment)
import phase3_dual


@cache
def _strip_factor(kappa, h, p, dual):
    """Zero-extended two-cell patch. Both x coordinates point toward its interface."""
    weight = 1 / kappa if dual else kappa

    def gram(b, c):
        mx = moment(b.left, c.left) + weight * moment(b.right, c.right)
        kx = (moment(derivative(b.left), derivative(c.left))
              + weight * moment(derivative(b.right), derivative(c.right)))
        return kx * moment(b.y, c.y) / h + h * mx * moment(derivative(b.y), derivative(c.y))

    system = Projection(gram, lambda b: F(0))
    s = (F(0), F(1))
    xs = [(s, s)]
    for i in range(1, p):
        xs.extend(((bubble(i), ZERO), (ZERO, bubble(i))))
    ys = [legendre(j) for j in range(p + 1)] if dual else [bubble(j) for j in range(1, p)]
    for y in ys:
        for left, right in xs:
            system.add(Mode(left, right, y))
    return system


def clear_local_caches():
    _strip_factor.cache_clear()
    phase3_dual.clear_patch_caches()


def local_energy(problem, trial, correction, upper_sq, *, halfwidth=F(1, 4), degree=4,
                 witness_degree=None):
    """Certify E(v) by projecting the frozen constitutive defect on compact spaces.

    Curl enrichments vanish normally at the artificial edges. Primal tests
    vanish on the entire patch boundary. Their computed energy is a lower
    bound on the original prediction error, even if v is not a Ritz solution.
    """
    h, raw = F(halfwidth), F(upper_sq)
    witness_degree = degree if witness_degree is None else witness_degree
    if not 0 < h <= HALF or min(degree, witness_degree) < 2 or raw < 0:
        raise ValueError("Need positive halfwidth <=1/2, degree >=2 and a squared gap")
    pieces = tuple(phase3_dual.strip_defect(problem, trial, correction, h))

    def rhs(mode, dual):
        value = F(0)
        for right, a, inward_sign, dx, dy in pieces:
            x = mode.right if right else mode.left
            if x == ZERO:
                continue
            if dual:
                value += inward_sign / a * (phase3_dual._dot(derivative(x), mode.y, dy)
                         - h * phase3_dual._dot(x, derivative(mode.y), dx))
            else:
                value += phase3_dual._dot(derivative(x), mode.y, dx)
                value += h * phase3_dual._dot(x, derivative(mode.y), dy)
        return value

    primal = _strip_factor(problem.kappa, h, witness_degree, False)
    flux = _strip_factor(problem.kappa, h, degree, True)
    low = primal.captured_for(lambda b: rhs(b, False))
    gain = flux.captured_for(lambda b: rhs(b, True))
    inside = sum(h / a * (phase3_dual._norm_terms(dx) + phase3_dual._norm_terms(dy))
                 for _, a, _, dx, dy in pieces)
    assert 0 <= low + gain <= inside <= raw
    return dict(upper_sq=raw - gain, lower_sq=low, flux_gain_sq=gain,
                inside_gap_sq=inside, outside_floor_sq=raw-inside,
                primal_dofs=len(primal.modes), flux_dofs=len(flux.modes))


def analyze(problem, trial, correction, upper_sq, *, j, old, halfwidth=F(1, 4), degree=4):
    """Return the raw strip interval for the frozen flux; old is its baseline diagnostic.

    Selecting the narrower certified interval prevents widening while keeping an
    exact rational center and squared radius. Either interval can prove a mismatch.
    """
    out = phase3_dual.local_interval(problem, trial, correction, upper_sq, j, halfwidth, degree)
    current = old["current_jump"]
    out["patch_center"] = out["center"]
    out["patch_radius_sq"] = out["radius_sq"]
    patch_missing = (out["center"] - current)**2 > out["radius_sq"]
    if old["radius_sq"] < out["radius_sq"]:
        out["center"] = old["true_jump_center"]
        out["radius_sq"] = old["radius_sq"]
    out["patch_missing"] = patch_missing
    out["certain_missing"] = old["certain_missing"] or patch_missing
    return out
