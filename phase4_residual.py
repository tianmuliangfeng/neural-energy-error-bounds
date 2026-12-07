"""Rational residual lift and small primal test spaces on two rectangles.

All vector and scalar fields below use shifted Legendre coefficients in the
cell coordinates. The horizontal physical derivative is twice the cell one.
"""
from fractions import Fraction as F
from functools import cache
from math import factorial

from modal_core import HALF, affine, legendre


@cache
def spectral(poly):
    """Power coefficients to shifted Legendre coefficients by exact moments."""
    result = []
    for i in range(len(poly)):
        c = sum(a * F(factorial(k)**2, factorial(k-i)*factorial(k+i+1))
                for k, a in enumerate(poly) if k >= i and a) * (2*i+1)
        if c:
            result.append((i, c))
    return tuple(result)


def add(out, key, value):
    if value:
        value += out.get(key, 0)
        if value:
            out[key] = value
        else:
            out.pop(key, None)


def tensor(out, x, y, c):
    for i, ai in x:
        for j, bj in y:
            add(out, (i, j), c*ai*bj)


def derivative(field, axis):
    out = {}
    for (i, j), c in field.items():
        degree = i if axis == 0 else j
        for n in range(degree-1, -1, -2):
            key = (n, j) if axis == 0 else (i, n)
            add(out, key, (2 if axis else 4)*(2*n+1)*c)
    return out


def inner(left, right):
    return sum((value*right[key] / ((2*key[0]+1)*(2*key[1]+1))
                for key, value in left.items() if key in right), F(0))


def bubble(n):
    c = F(1, 2*(2*n+1))
    return ((n-1, -c), (n+1, c))


def projected_rhs(field, x, y):
    return sum((a*b*field.get((i, j), 0)/((2*i+1)*(2*j+1))
                for i, a in x for j, b in y), F(0))


def split_fields(problem, trial):
    problem.validate_trial(trial)
    cells = []
    value = F(0)
    for side, a in (('left', F(1)), ('right', problem.kappa)):
        v, f = {}, {}
        for mode, c in trial.items():
            if c:
                tensor(v, spectral(getattr(mode, side)), spectral(mode.y), c)
        for mode in problem.loads:
            tensor(f, spectral(getattr(mode, side)), spectral(mode.y), F(1))
        vx, vy = derivative(v, 0), derivative(v, 1)
        value += HALF*(a*(inner(vx, vx)+inner(vy, vy))-2*inner(v, f))
        residual = dict(f)
        for term in (derivative(vx, 0), derivative(vy, 1)):
            for key, c in term.items():
                add(residual, key, a*c)
        cells.append((a, residual, vx))
    jump = {}
    for side, (a, residual, vx) in enumerate(cells):
        for (i, j), c in vx.items():
            add(jump, j, (a*(-1)**i if side else -a)*c)
    return cells, jump, value


def local_lift(cells, jump):
    """Balance each divergence coefficient and the physical interface normal."""
    norm = F(0)
    fields = []
    for side, (a, residual, _) in enumerate(cells):
        dx, dy = {}, {}
        for (i, j), c in residual.items():
            # The x primitive vanishes at the material interface. The y
            # primitive can use its minimum-L2 integration constant.
            x = bubble(i) if i else ((0, HALF if side else -HALF), (1, HALF))
            y = bubble(j) if j else ((1, HALF),)
            if j == 1:
                y = ((2, F(1, 6)),)
            cost_x = sum(b*b/(2*k+1) for k, b in x)/(4*(2*j+1))
            cost_y = sum(b*b/(2*k+1) for k, b in y)/(2*i+1)
            w = cost_y/(cost_x+cost_y)
            for k, b in x:
                add(dx, (k, j), -c*w*b/2)
            for k, b in y:
                add(dy, (i, k), -c*(1-w)*b)
        for j, c in jump.items():
            add(dx, (0, j), c*(1 if not side else -a)/(1+cells[1][0]))
        fields.append((dx, dy))
        norm += HALF*(inner(dx, dx)+inner(dy, dy))/a
    return fields, norm


@cache
def _restricted(n, side):
    # The half of the material cell next to the interface. Its local x
    # coordinate still increases in the physical positive direction.
    return spectral(affine(legendre(n), 0 if side else HALF, HALF))


def _candidate_tests(cells, jump, *, strip, degree):
    width = F(1, 4) if strip else HALF
    residuals = []
    for side, (a, field, _) in enumerate(cells):
        if strip:
            restricted = {}
            for (i, j), value in field.items():
                for k, coeff in _restricted(i, side):
                    add(restricted, (k, j), value*coeff)
            field = restricted
        residuals.append(field)
    candidates = []
    hats = (((0, HALF), (1, HALF)), ((0, HALF), (1, -HALF)))
    for j in range(1, degree):
        y = bubble(j)
        mass_y = sum(b*b/(2*n+1) for n, b in y)
        stiffness_y = F(1, 2*j+1)
        rhs = sum((b*jump.get(n, 0)/(2*n+1) for n,b in y), F(0))
        for side in range(2):
            rhs += width*projected_rhs(residuals[side], hats[side], y)
        gram = (1+cells[1][0])*(mass_y/width+width*stiffness_y/3)
        if rhs:
            candidates.append((rhs*rhs/gram, rhs/gram, rhs, -1, 0, j))
        for i in range(1, degree):
            x = bubble(i)
            mass_x = sum(b*b/(2*n+1) for n, b in x)
            unit = mass_y/(width*(2*i+1))+width*mass_x*stiffness_y
            for side, (a, _, _) in enumerate(cells):
                rhs = width*projected_rhs(residuals[side], x, y)
                if rhs:
                    gram = a*unit
                    candidates.append((rhs*rhs/gram, rhs/gram, rhs, side, i, j))
    return candidates, hats, width


def witness(cells, jump, *, strip=False, degree=7, count=6):
    """One steepest-descent direction using the largest scaled test residuals."""
    candidates, hats, width = _candidate_tests(cells, jump, strip=strip, degree=degree)
    chosen = sorted(candidates, reverse=True)[:count]
    gradients = [({}, {}), ({}, {})]
    work = F(0)
    for _, weight, rhs, where, i, j in chosen:
        work += weight*rhs
        for side, (gx, gy) in enumerate(gradients):
            if where != -1 and where != side:
                continue
            x = hats[side] if where == -1 else bubble(i)
            xprime = ((0, F(1) if not side else F(-1)),) if where == -1 else ((i, F(1)),)
            tensor(gx, xprime, bubble(j), weight/width)
            tensor(gy, x, ((j, F(1)),), weight)
    norm = sum(width*cells[side][0]*(inner(gx, gx)+inner(gy, gy))
               for side, (gx, gy) in enumerate(gradients))
    return dict(squared=work*work/norm if norm else F(0), count=len(chosen),
                work=work, norm=norm, gradients=gradients)


def on_strip(field, side):
    out = {}
    for (i,j), val in field.items():
        for k,coeff in _restricted(i,side):
            add(out,(k,j),val*coeff)
    return out


def enriched_lower(cells, global_test, strip_test):
    """Exact projection on the two selected scalar witnesses."""
    norm, work = global_test["norm"], global_test["work"]
    if not norm:
        return strip_test["squared"]
    cross = F(0)
    for side, (a, _, _) in enumerate(cells):
        for full, small in zip(global_test["gradients"][side],strip_test["gradients"][side]):
            cross += a*inner(small,on_strip(full,side))/4
    schur = strip_test["norm"]-cross*cross/norm
    rhs = strip_test["work"]-cross*work/norm
    if schur < 0 or (not schur and rhs):
        raise ArithmeticError("Inconsistent overlap between the global and strip witnesses")
    return global_test["squared"] + (rhs*rhs/schur if schur else 0)


@cache
def curl_directions(degree, side, strip):
    """Cell streams vanish at the material interface, with a free outer trace."""
    result = []
    width = F(1, 4) if strip else HALF
    for i in range(1 if strip else 0, degree+1):
        x = bubble(i) if i else ((0, HALF if side else -HALF), (1, HALF))
        for j in range(degree+1):
            y = bubble(j) if j else ((1, HALF),)
            if j == 1:
                y = ((2, F(1,6)),)
            dx = {(k,j): b for k,b in x}
            dy = {(i,k): -b/width for k,b in y}
            unit = inner(dx,dx)+inner(dy,dy)
            result.append((dx, dy, unit))
    return result


def relax_flux(cells, fields, upper, target, *, degree=6, max_modes=8, strip=False):
    """Greedily correct divergence-free components, stopping on the strict bound."""
    width = F(1, 4) if strip else HALF
    if strip:
        fields = [tuple(on_strip(v,side) for v in pair) for side,pair in enumerate(fields)]
    directions = [(side, dx, dy, norm, width/cells[side][0])
                  for side in range(2) for dx,dy,norm in curl_directions(degree,side,strip)]
    for step in range(max_modes):
        if upper <= target:
            return upper, step
        best, selected = F(0), None
        for side, dx, dy, norm, weight in directions:
            vx, vy = fields[side]
            dot = inner(dx,vx)+inner(dy,vy)
            gain = weight*dot*dot/norm
            if gain > best:
                best, selected = gain, (vx, vy, dx, dy, dot/norm)
        if selected is None:
            return upper, step
        vx, vy, dx, dy, coeff = selected
        for dest, base in ((vx,dx),(vy,dy)):
            for key, value in base.items():
                add(dest,key,-coeff*value)
        upper -= best
    return upper, max_modes


def clear_caches():
    spectral.cache_clear()
    _restricted.cache_clear()
    curl_directions.cache_clear()
