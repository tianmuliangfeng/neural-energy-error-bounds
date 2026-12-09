"""Strict energy distance to a certified FE field; separate floating-point diagnostic."""
from fractions import Fraction as F
from functools import cached_property
from math import ceil, comb, fsum, sqrt, tanh
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline import activate

activate()
from completion_cert import norm_interval
from completion_fem import basis, solve_fem
from completion_load import sqrt_upper
from completion_quadrature import AuditJets, Integration
from phase5_certify import decision
from phase5_data import DiffusionCase
from phase5_integral import Dyadic
from phase8_cert import mapped, metric
from phase8_optimize import gauss


BITS = 70


def squared_range(lo, hi, bits):
    upper = max(lo * lo, hi * hi)
    lower = 0 if lo <= 0 <= hi else min(lo * lo, hi * hi)
    return lower >> bits, -((-upper) >> bits)


def gradient_polynomials(field, side, span):
    """Power coefficients of d_t and d_y of the FE polynomial in (xi,y)."""
    degrees = tuple(field["degrees"])
    p = degrees[side]
    powers = [[F(0) for _ in range(p + 1)] for _ in range(p + 1)]
    for coef, mode in zip(field["temperature"], basis(degrees, False), strict=True):
        c = F(coef)
        for i, x in enumerate(mode.right if side else mode.left):
            if x and c:
                for j, y in enumerate(mode.y):
                    powers[i][j] += c * x * y
    xt = [[(i + 1) * v / span for v in powers[i + 1]] for i in range(p)]
    yt = [[(j + 1) * row[j + 1] for j in range(p)] for row in powers]
    return xt, yt


def bernstein_relative_derivatives(power, axis):
    """Global sup bounds of |partial^k p / k!| on the normalized square."""
    p, q = len(power) - 1, len(power[0]) - 1
    first = [[sum(power[h][j] * F(comb(i, h), comb(p, h)) for h in range(i + 1))
              for j in range(q + 1)] for i in range(p + 1)]
    bern = [[sum(row[h] * F(comb(j, h), comb(q, h)) for h in range(j + 1))
             for j in range(q + 1)] for row in first]
    lines = list(zip(*bern)) if axis == 0 else bern
    degree = len(lines[0]) - 1
    result = []
    for k in range(degree + 1):
        result.append(comb(degree, k) * max(abs(c) for row in lines for c in row))
        lines = [[b - a for a, b in zip(row, row[1:])] for row in lines]
    return result


def horner(intervals, argument, dy):
    value = (0, 0)
    for c in reversed(intervals):
        a, b = dy.mul(value, argument)
        value = a + c[0], b + c[1]
    return value


class PatchGradient:
    def __init__(self, field, side, interval):
        self.lo, hi = interval
        self.span = hi - self.lo
        self.dy = Dyadic(BITS)
        self.power = gradient_polynomials(field, side, self.span)

    @cached_property
    def float_power(self):
        return [[[float(v) for v in row] for row in matrix] for matrix in self.power]

    @cached_property
    def columns(self):
        return [[[self.dy.point(c) for c in col] for col in zip(*matrix)] for matrix in self.power]

    @cached_property
    def bounds(self):
        return [[bernstein_relative_derivatives(matrix, axis) for matrix in self.power]
                for axis in (0, 1)]

    def scaled_jets(self, axis, length, order):
        step = length / self.span if axis == 0 else length
        return [[ceil(v * step**k * self.dy.unit) for k, v in enumerate(bounds[:order + 1])]
                for bounds in self.bounds[axis]]

    def at_t(self, t):
        xi = self.dy.point((t - self.lo) / self.span)
        return [[horner(col, xi, self.dy) for col in matrix] for matrix in self.columns]

    def float_gradient(self, xi, y):
        def value(table):
            v = 0.
            for row in reversed(table):
                c = 0.
                for a in reversed(row):
                    c = c * y + a
                v = v * xi + c
            return v
        return tuple(value(matrix) for matrix in self.float_power)


class DistanceJets:
    def __init__(self, jets, patches):
        self.source, self.patches = jets, patches

    def directional(self, rect, right):
        s = self.source
        al = s.algebra
        x0, x1, y0, y1 = rect
        area = (x1 - x0) * (y1 - y0)
        cx, cy, _ = s.coefficients[right]
        ranges = s.real_ranges(rect)
        errors = []
        for axis, length in enumerate((x1 - x0, y1 - y0)):
            bx, dx = s.bubbles(x0, x1, axis == 0)
            by, dy = s.bubbles(y0, y1, axis == 1)
            net, nx, ny = s.network_jets(axis, length, *ranges)
            bubble = al.product(bx, by)
            vx = al.add(al.product(al.product(dx, by), net), al.product(bubble, nx))
            vy = al.add(al.product(al.product(bx, dy), net), al.product(bubble, ny))
            wx, wy = self.patches[right].scaled_jets(axis, length, s.order)
            gx, gy = al.add(vx, wx), al.add(vy, wy)
            def coefficient(k):
                return cx * al.coefficient(gx, gx, k) + cy * al.coefficient(gy, gy, k)
            errors.append(area * (s.h * coefficient(s.order) + s.b * coefficient(1)) / s.unit)
        return errors


class DistanceIntegral(Integration):
    def __init__(self, case, network, coordinate, patches):
        self.patches = patches
        self.fe_cache = {}
        super().__init__(case, network, coordinate, bits=BITS, n=6)

    def insert(self, rect, right):
        # Integration's constructor inserts both root panels, so install the
        # squared-gradient remainder before the very first panel is visited.
        if isinstance(self.jets, AuditJets):
            self.jets = DistanceJets(self.jets, self.patches)
        super().insert(rect, right)

    def panel(self, rect, right):
        d = self.dy
        cx, cy, _ = self.coeffs[right]
        _, ex, ey = self.model.errors
        x0, x1, y0, y1 = rect
        xs, ys = self.axis_grid(x0, x1), self.axis_grid(y0, y1)
        lo = hi = 0
        for t, wt in xs:
            key = right, t
            if key not in self.fe_cache:
                self.fe_cache[key] = self.patches[right].at_t(t)
            px, py = self.fe_cache[key]
            col_lo = col_hi = 0
            for y, wy in ys:
                _, vx, vy = self.model.field(t, y)
                yy = d.point(y)
                ax, bx = horner(px, yy, d)
                ay, by = horner(py, yy, d)
                gx = d.mul(cx, squared_range(vx - ex - bx, vx + ex - ax, BITS))
                gy = d.mul(cy, squared_range(vy - ey - by, vy + ey - ay, BITS))
                a, b = d.mul(wy, (gx[0] + gy[0], gx[1] + gy[1]))
                col_lo += a
                col_hi += b
            a, b = d.mul(wt, (col_lo, col_hi))
            lo += a
            hi += b
        self.nodes += len(xs) * len(ys)
        self.quad_panels += 1
        return lo, hi


def floating_gradient(net):
    """Evaluate d_t,d_y by forward differentiation in ordinary binary64."""
    layer = [(float(F(p)), float(F(q)), float(F(b))) for (p,q),b in zip(net["W1"],net["b1"])]
    hidden = [([float(F(v)) for v in row], float(F(b)), float(F(c)))
              for row, b, c in zip(net["W2"], net["b2"], net["w3"])]
    bias = float(F(net["b3"]))
    def evaluate(t, y):
        first = [tanh(p*t + q*y + b) for p, q, b in layer]
        dx = [p*(1-h*h) for (p,_,_), h in zip(layer, first)]
        dy = [q*(1-h*h) for (_,q,_), h in zip(layer, first)]
        value, nx, ny = bias, 0., 0.
        for row, b, c in hidden:
            h = tanh(b + fsum(w*z for w,z in zip(row,first)))
            value += c*h
            nx += c*(1-h*h)*fsum(w*z for w,z in zip(row,dx))
            ny += c*(1-h*h)*fsum(w*z for w,z in zip(row,dy))
        bt, by = t*(1-t), y*(1-y)
        return (1-2*t)*by*value + bt*by*nx, bt*(1-2*y)*value + bt*by*ny
    return evaluate


class Reference:
    def __init__(self, a, k, load, tol):
        self.case = DiffusionCase(a, k, ())
        self.solve = solve_fem(a, k, (F(tol)/4)**2, load=load)
        self.eta = sqrt_upper(self.solve["upper_sq"], BITS)
        self.degrees = tuple(self.solve["field"]["degrees"])
        self._patches = {}

    def patches(self, coord):
        if coord not in ("physical", "resistance"):
            raise ValueError("Unrecognized coordinate")
        if coord not in self._patches:
            split = self.case.interface if coord == "physical" else mapped(self.case, self.case.interface)
            self._patches[coord] = [PatchGradient(self.solve["field"], side, interval)
                                    for side, interval in enumerate(((F(0), split), (split, F(1))))]
        return self._patches[coord]

    def assess(self, net, coord, width, cap, tol):
        if width <= 0 or cap < 2:
            raise ValueError("Positive integration target and at least two leaves required")
        integration = DistanceIntegral(self.case, net, coord, self.patches(coord))
        lo, hi = integration.tighten(F(width), cap)
        lo = max(F(0), lo)
        low, high = norm_interval(lo, hi, F(0), F(0), self.eta, BITS)
        return dict(lower_sq=low, upper_sq=high, decision=decision(low, high, F(tol)),
                    nodes=integration.nodes, panels=len(integration.queue),
                    distance_lower_sq=lo, distance_upper_sq=hi, reference_eta=self.eta,
                    distance_width_reached=hi-lo <= width)

    def gauss16(self, net, coord, tol):
        gradient = floating_gradient(net)
        nodes = gauss(16)
        contributions = []
        for side, patch in enumerate(self.patches(coord)):
            a = self.case.kappa if side else F(1)
            cx, cy = metric(self.case, bool(side))[:2] if coord == "resistance" else (a, a)
            span = float(patch.span)
            for q, wq in nodes:
                t = float(patch.lo) + span*q
                for y, weight_y in nodes:
                    vx, vy = gradient(t, y)
                    wx, wy = patch.float_gradient(q, y)
                    contributions.append(wq*weight_y*span*(float(cx)*(vx-wx)**2 + float(cy)*(vy-wy)**2))
        distance = sqrt(fsum(contributions))
        return dict(approx_distance=distance, decision="accept" if distance <= float(tol) else "reject",
                    nodes=2*16*16)
