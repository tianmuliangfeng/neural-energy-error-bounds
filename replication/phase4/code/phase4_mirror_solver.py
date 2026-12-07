"""Mirror-first energy certification with prediction-independent geometry.

Only canonical hierarchical shape identifiers or integer monomial degrees may
enter the caches used for evaluating the prediction's primal energy. Every
call contracts the coefficients supplied with that particular prediction.
"""

from dataclasses import dataclass
from functools import cache
from time import perf_counter

from modal_core import (F, HALF, ONE, ZERO, clear_geometry_caches, derivative,
                        legendre, moment, primal_mode)
import phase4_core as core
import phase4_solver as frozen


_mirror = core.prepare(6)
_enriched = core.prepare(8)
_layouts = {}


def _label(mode):
    """Recognise an exact template, without memoising the input polynomials."""
    j = len(mode.y) - 2
    if j < 1:
        return None
    if mode.right == ZERO and len(mode.left) >= 3:
        key = ("left", len(mode.left) - 2, j)
    elif mode.left == ZERO and len(mode.right) >= 3:
        key = ("right", len(mode.right) - 2, j)
    elif len(mode.left) == len(mode.right) == 2:
        key = ("hat", 0, j)
    else:
        return None
    return key if mode == primal_mode(*key) else None


@dataclass(frozen=True)
class TrialGeometry:
    pairs: tuple
    loads: tuple


def _build_layout(labels):
    modes = [primal_mode(*label) for label in labels]
    pairs, loads = [], []
    for i, p in enumerate(modes):
        my = (moment(ONE, p.y), moment(legendre(1), p.y))
        ml, mr = HALF * moment(ONE, p.left), HALF * moment(ONE, p.right)
        loads.append((ml*my[0], ml*my[1], mr*my[0], mr*my[1]))
        for j in range(i + 1):
            q = modes[j]
            mass = moment(p.y, q.y)
            stiff = moment(derivative(p.y), derivative(q.y))
            if not (mass or stiff):
                continue
            weights = []
            for x, X in ((p.left, q.left), (p.right, q.right)):
                g = (2 * moment(derivative(x), derivative(X)) * mass
                     + HALF * moment(x, X) * stiff)
                weights.append(g if i == j else 2*g)
            if any(weights):
                pairs.append((i, j, *weights))
    return TrialGeometry(tuple(pairs), tuple(loads))


def _contract(geometry, coefficients, channels, kappa):
    energy_l = energy_r = source = F(0)
    amplitudes = (*channels[0], *channels[1])
    for c, row in zip(coefficients, geometry.loads):
        if c:
            source += c * sum((f*w for f, w in zip(amplitudes, row) if f and w), F(0))
    for i, j, gl, gr in geometry.pairs:
        if coefficients[i] and coefficients[j]:
            c = coefficients[i] * coefficients[j]
            if gl:
                energy_l += c * gl
            if gr:
                energy_r += c * gr
    return energy_l + kappa*energy_r - 2*source


@cache
def _monomial_gram(i, j, k, l):
    # Physical stiffness on one half of the square, in powers of t=2r.
    dx = F(2*i*k, (i+k-1)*(j+l+1)) if i and k else F(0)
    dy = F(j*l, 2*(i+k+1)*(j+l-1)) if j and l else F(0)
    return dx + dy


def _generic_value(problem, trial, channels):
    """Contract on the canonical monomials. The actual field is transient."""
    coeffs = {mode: F(c) for mode, c in trial.items() if c}
    problem.validate_trial(coeffs)
    value = F(0)
    for side, a, (f0, f1) in zip(("left", "right"), (F(1), problem.kappa), channels):
        field = {}
        for mode, coefficient in coeffs.items():
            for i, x in enumerate(getattr(mode, side)):
                if x:
                    for j, y in enumerate(mode.y):
                        if y:
                            key = (i, j)
                            field[key] = field.get(key, F(0)) + coefficient*x*y
        terms = sorted((ij, c) for ij, c in field.items() if c)
        energy = source = F(0)
        for n, ((i, j), c) in enumerate(terms):
            # Integral of y^j L1(y) is j/((j+1)(j+2)); -2(f,v) also
            # includes the half-width Jacobian.
            source += c * (f0/(j+1) + f1*F(j, (j+1)*(j+2))) / (i+1)
            energy += c*c*_monomial_gram(i, j, i, j)
            for m in range(n):
                (k, l), b = terms[m]
                energy += 2*c*b*_monomial_gram(k, l, i, j)
        value += a*energy - source
    return value


def primal_energy_value(problem, trial, channels):
    labelled = []
    for mode, coefficient in trial.items():
        key = _label(mode)
        if key is None:
            return _generic_value(problem, trial, channels), "polynomial", 0, 0, 0
        labelled.append((key, F(coefficient)))
    labelled.sort(key=lambda row: row[0])
    labels = tuple(key for key, _ in labelled)
    geometry = _layouts.get(labels)
    built = geometry is None
    if built:
        geometry = _build_layout(labels)
        _layouts[labels] = geometry
    # Every canonical template satisfies all boundary and continuity traces
    # separately. Arbitrary external polynomials go through validate_trial.
    value = _contract(geometry, tuple(c for _, c in labelled), channels, problem.kappa)
    return value, "hierarchical", int(built), int(not built), len(geometry.pairs)


def clear_caches():
    global _mirror, _enriched
    _mirror = core.prepare(6)
    _enriched = core.prepare(8)
    _layouts.clear()
    _monomial_gram.cache_clear()
    frozen.clear_caches()
    clear_geometry_caches()


def certify_prediction(problem, trial, tol=F(3, 200)):
    """Try degree six, enrich unresolved supported loads to eight, then fall back."""
    tol = F(tol)
    if tol <= 0:
        raise ValueError("A positive tolerance is required")
    clock = perf_counter()
    channels = core._load_channels(problem.loads)
    data = dict(value_sec=0.0, mirror_sec=0.0, fallback_sec=0.0,
                geometry_route="unsupported", layout_built=0, layout_reused=0,
                primal_geometry_pairs=0, new_block_dofs=0, active_blocks="",
                mirror6_sec=0.0, mirror8_sec=0.0, mirror8_calls=0,
                mirror6_new_block_dofs=0, mirror8_new_block_dofs=0)
    upper = lower = None
    route = ""
    if channels is not None:
        value, geom, built, reused, pairs = primal_energy_value(problem, trial, channels)
        built_at = perf_counter()
        result = core.bounds(problem, trial, _mirror, primal_value=value)
        elapsed = perf_counter()-built_at
        dofs = result["new_primal_dofs"] + result["new_flux_dofs"]
        data.update(value_sec=built_at-clock, mirror_sec=elapsed, mirror6_sec=elapsed,
                    geometry_route=geom, layout_built=built, layout_reused=reused,
                    primal_geometry_pairs=pairs, active_blocks=" ".join(result["active_blocks"]),
                    new_block_dofs=dofs, mirror6_new_block_dofs=dofs)
        lower, upper = result["lower_sq"], result["upper_sq"]
        route = "mirror6"
        if frozen.decision(upper, lower, tol) == "undecided":
            clock = perf_counter()
            tighter = core.bounds(problem, trial, _enriched, primal_value=value)
            elapsed = perf_counter()-clock
            higher_dofs = tighter["new_primal_dofs"] + tighter["new_flux_dofs"]
            lower, upper = max(lower, tighter["lower_sq"]), min(upper, tighter["upper_sq"])
            data.update(mirror8_calls=1, mirror8_sec=elapsed,
                        mirror_sec=data["mirror6_sec"]+elapsed, mirror8_new_block_dofs=higher_dofs,
                        new_block_dofs=dofs+higher_dofs)
            route += "+mirror8"
    if upper is None or frozen.decision(upper, lower, tol) == "undecided":
        clock = perf_counter()
        backup = frozen.certify_prediction(problem, trial, tol)
        data["fallback_sec"] = perf_counter()-clock
        if upper is None:
            upper, lower, value = backup["upper_sq"], backup["lower_sq"], backup["primal_value"]
        else:
            if value != backup["primal_value"]:
                raise ArithmeticError("The two certificates used different primal energies")
            upper = min(upper, backup["upper_sq"])
            lower = max(lower, backup["lower_sq"])
        route = (route + "+" if route else "") + "fallback:" + backup["route"]
    if not 0 <= lower <= upper:
        raise ArithmeticError("Inconsistent global certificate")
    return dict(status=frozen.decision(upper, lower, tol), route=route, primal_value=value,
                lower_sq=lower, upper_sq=upper, **data)
