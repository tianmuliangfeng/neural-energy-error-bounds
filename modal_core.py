"""Exact polynomial integration and incremental Ritz projection on a two-patch square.

The material interface is x=1/2. Within a patch t=2*x or t=2*x-1,
and all univariate polynomials use ascending powers of their argument.
"""

from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import cache


HALF = F(1, 2)
ZERO = (F(0),)
ONE = (F(1),)


def poly(values):
    """Canonical coefficient tuple; the zero polynomial is (0,)."""
    if isinstance(values, (int, F)):
        values = (values,)
    result = [F(v) for v in values]
    while result and not result[-1]:
        result.pop()
    return tuple(result) or ZERO


def plus(p, q):
    out = list(p) + [F(0)] * max(0, len(q) - len(p))
    for i, value in enumerate(q):
        out[i] += value
    return poly(out)


def scale(p, factor):
    return poly(factor * v for v in p)


def multiply(p, q):
    out = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return poly(out)


def at(p, s):
    result = F(0)
    for coefficient in reversed(p):
        result = result * s + coefficient
    return result


@cache
def derivative(p):
    return poly(i * p[i] for i in range(1, len(p)))


@cache
def primitive(p):
    if p == ZERO:
        return ZERO
    return (F(0),) + tuple(F(value, i + 1) for i, value in enumerate(p))


@cache
def moment(p, q):
    """Integral on [0,1] of a product in ascending powers."""
    return sum((F(a * b, i + j + 1) for i, a in enumerate(p) if a
                for j, b in enumerate(q) if b), F(0))


def affine(p, intercept, slope):
    """Coefficients of p(intercept + slope*t)."""
    transform = (intercept, slope)
    out = ZERO
    for value in reversed(p):
        out = plus(multiply(out, transform), (value,))
    return out


@cache
def legendre(n):
    """L_n(t) = P_n(2t-1) on [0,1]."""
    if n < 0:
        raise ValueError("Legendre degree must be nonnegative")
    if n == 0:
        return ONE
    if n == 1:
        return poly((-1, 2))
    leading = scale(multiply(legendre(1), legendre(n - 1)), F(2*n-1, n))
    return plus(leading, scale(legendre(n - 2), F(1-n, n)))


@cache
def bubble(i):
    if i < 1:
        raise ValueError("A primal bubble needs index >= 1")
    return primitive(legendre(i))


@dataclass(frozen=True)
class Mode:
    """Separable x(t)*y(y), with independent polynomial x factors on either side."""

    left: tuple
    right: tuple
    y: tuple
    _digest: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("left", "right", "y"):
            object.__setattr__(self, name, poly(getattr(self, name)))
        object.__setattr__(self, "_digest", hash((self.left, self.right, self.y)))

    def __hash__(self):
        return self._digest


@cache
def primal_mode(kind, i, j):
    y = bubble(j)
    if kind == "hat" and i == 0:
        return Mode((0, 1), (1, -1), y)
    if kind == "left":
        return Mode(bubble(i), ZERO, y)
    if kind == "right":
        return Mode(ZERO, bubble(i), y)
    raise ValueError("Use ('hat',0,j), ('left',i,j) or ('right',i,j)")


def trial_basis(degree):
    """Conforming Q_degree on both rectangles with zero exterior trace."""
    if degree < 2:
        raise ValueError("degree must be at least two")
    modes = [primal_mode("hat", 0, j) for j in range(1, degree)]
    for side in ("left", "right"):
        modes.extend(primal_mode(side, i, j) for i in range(1, degree) for j in range(1, degree))
    return tuple(modes)


@cache
def stream_mode(kind, i, j):
    y = legendre(j)
    if kind == "global":
        x = legendre(i)
        return Mode(affine(x, 0, HALF), affine(x, HALF, HALF), y)
    if kind == "hinge" and i >= 1:
        return Mode(ZERO, (0,) * i + (1,), y)
    raise ValueError("Use 'global' or 'hinge' with hinge index >= 1")


def clear_geometry_caches():
    """Reset shared polynomial geometry caches for cold-start timings."""
    for function in (moment, derivative, primitive, legendre, bubble, primal_mode, stream_mode):
        function.cache_clear()


def _boundary_traces(v, exterior):
    interface, x0, x1 = ZERO, ZERO, ZERO
    y_edges = [ZERO, ZERO, ZERO, ZERO]
    for mode, coefficient in v.items():
        difference = at(mode.left, 1) - at(mode.right, 0)
        interface = plus(interface, scale(mode.y, coefficient * difference))
        if exterior:
            x0 = plus(x0, scale(mode.y, coefficient * at(mode.left, 0)))
            x1 = plus(x1, scale(mode.y, coefficient * at(mode.right, 1)))
            for i, (piece, edge) in enumerate(((mode.left, 0), (mode.right, 0),
                                               (mode.left, 1), (mode.right, 1))):
                y_edges[i] = plus(y_edges[i], scale(piece, coefficient * at(mode.y, edge)))
    return [interface] + ([x0, x1] + y_edges if exterior else [])


class Problem:
    def __init__(self, kappa, loads):
        self.kappa = F(kappa)
        if self.kappa <= 0:
            raise ValueError("kappa must be positive")
        self.loads = tuple(loads)
        self.tau = tuple(self._horizontal_lift(p) for p in self.loads)
        self._gram = {}
        self._linear = {}

    @staticmethod
    def _horizontal_lift(p):
        left = scale(primitive(p.left), -HALF)
        right = plus(scale(primitive(p.right), -HALF), (at(left, 1),))
        return Mode(left, right, p.y)

    def inner(self, p, q, dual=False):
        """Primal energy or rotated-gradient dual inner product."""
        key = (p, q, bool(dual))
        if key in self._gram:
            return self._gram[key]
        ax = 1 / self.kappa if dual else self.kappa
        mass_x = moment(p.left, q.left) + ax * moment(p.right, q.right)
        stiff_x = (moment(derivative(p.left), derivative(q.left))
                   + ax * moment(derivative(p.right), derivative(q.right)))
        value = 2 * stiff_x * moment(p.y, q.y)
        value += HALF * mass_x * moment(derivative(p.y), derivative(q.y))
        self._gram[key] = self._gram[q, p, bool(dual)] = value
        return value

    @staticmethod
    def _mass(p, q, right_weight, qy):
        x_integral = moment(p.left, q.left) + right_weight * moment(p.right, q.right)
        return HALF * x_integral * moment(p.y, qy)

    def load(self, mode):
        key = ("load", mode)
        if key not in self._linear:
            self._linear[key] = sum((self._mass(f, mode, 1, mode.y) for f in self.loads), F(0))
        return self._linear[key]

    def dual_rhs(self, mode):
        key = ("dual", mode)
        if key not in self._linear:
            self._linear[key] = -sum((self._mass(t, mode, 1/self.kappa, derivative(mode.y))
                                      for t in self.tau), F(0))
        return self._linear[key]

    def tau_sq(self):
        if "tau" not in self._linear:
            self._linear["tau"] = sum((self._mass(p, q, 1/self.kappa, q.y)
                                       for p in self.tau for q in self.tau), F(0))
        return self._linear["tau"]

    @staticmethod
    def validate_trial(v):
        if any(trace != ZERO for trace in _boundary_traces(v, exterior=True)):
            raise ValueError("Trial field must be continuous with zero exterior trace")

    @staticmethod
    def validate_stream(corr):
        if any(trace != ZERO for trace in _boundary_traces(corr, exterior=False)):
            raise ValueError("The correcting stream function must be continuous")

    def _quadratic(self, v, dual):
        items = [(mode, coefficient) for mode, coefficient in v.items() if coefficient]
        result = F(0)
        for i, (mode, coefficient) in enumerate(items):
            result += coefficient**2 * self.inner(mode, mode, dual)
            for j in range(i):
                other, d = items[j]
                result += 2 * coefficient * d * self.inner(mode, other, dual)
        return result

    def primal_value(self, v):
        v = {p: F(d) for p, d in v.items()}
        self.validate_trial(v)
        return self._quadratic(v, False) - 2 * sum((d*self.load(p) for p, d in v.items()), F(0))

    def certificate_sq(self, v, corr):
        corr = {p: F(d) for p, d in corr.items()}
        self.validate_stream(corr)
        energy = self.primal_value(v) + self.tau_sq() + self._quadratic(corr, True)
        return energy - 2*sum((d*self.dual_rhs(p) for p, d in corr.items()), F(0))

    @staticmethod
    def value(v, x, y):
        if x < HALF:
            return sum((d * at(p.left, 2*x) * at(p.y, y) for p, d in v.items()), F(0))
        return sum((d * at(p.right, 2*x-1) * at(p.y, y) for p, d in v.items()), F(0))


@dataclass
class _Candidate:
    """Products with successively appended orthogonal vectors."""

    products: list
    norm: F
    residual: F


class Projection:
    """Incremental unnormalized Gram-Schmidt with an exact Schur-complement score.

    'captured' is the squared dual norm on the span; adding a direction
    increases it by gain(direction). Independent zero-gain directions may be
    explicitly included in a prescribed background space. Dependent ones are skipped.
    """

    def __init__(self, gram, rhs):
        self.gram = gram
        self.rhs = rhs
        self.modes = []
        self._norms = []
        self._rows = []
        self._orth_rhs = []
        self._pending = {}
        self._selected = set()
        self.captured = F(0)

    def _candidate(self, mode):
        if mode not in self._pending:
            self._pending[mode] = _Candidate([], self.gram(mode, mode), self.rhs(mode))
        state = self._pending[mode]
        for i in range(len(state.products), len(self.modes)):
            cross = self.gram(mode, self.modes[i])
            cross -= sum((s * state.products[j] for j, s in self._rows[i]), F(0))
            state.products.append(cross)
            if cross:
                ratio = cross / self._norms[i]
                state.norm -= ratio * cross
                state.residual -= ratio * self._orth_rhs[i]
        if state.norm < 0 or (not state.norm and state.residual):
            raise ArithmeticError("Inconsistent Gram data in exact projection")
        return state

    def gain(self, mode):
        if mode in self._selected:
            return F(0)
        state = self._candidate(mode)
        return state.residual**2 / state.norm if state.norm else F(0)

    def add(self, mode):
        if mode in self._selected:
            return F(0)
        state = self._candidate(mode)
        if not state.norm:
            return F(0)
        improvement = state.residual**2 / state.norm
        self.captured += improvement
        self._rows.append([(j, cross/self._norms[j])
                           for j, cross in enumerate(state.products) if cross])
        self._norms.append(state.norm)
        self._orth_rhs.append(state.residual)
        self.modes.append(mode)
        self._selected.add(mode)
        del self._pending[mode]
        return improvement

    def coefficients(self):
        coefficients = [r/n for r, n in zip(self._orth_rhs, self._norms)]
        for i in reversed(range(len(coefficients))):
            for j, ratio in self._rows[i]:
                coefficients[j] -= ratio * coefficients[i]
        return dict(zip(self.modes, coefficients))

    def captured_for(self, rhs):
        """Squared projection norm for another functional on the same factored space."""
        transformed = []
        total = F(0)
        for mode, row, norm in zip(self.modes, self._rows, self._norms):
            value = rhs(mode) - sum((l * transformed[j] for j, l in row), F(0))
            transformed.append(value)
            total += value**2 / norm
        return total
