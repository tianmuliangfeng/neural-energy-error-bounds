"""Rational compliance enclosures on two rectangles with a vertical interface.

The domain is the unit square, with zero Dirichlet data and conductivity 1
on the left and kappa on the right. No reference field enters either bound.
"""

from fractions import Fraction as F
from functools import cache

from modal_core import (HALF, ONE, ZERO, Mode, Problem, Projection, at, bubble,
                        clear_geometry_caches, derivative, legendre, moment, plus,
                        primitive, scale, trial_basis)
import phase4_core
from select_modes_2d import load_family


@cache
def _mirror(degree):
    return phase4_core.prepare(degree)


@cache
def _geometry(interface, kappa, degree, dual):
    """Load-independent factor of the primal or stream energy Gram matrix."""
    weights = ((interface, F(1)), (1-interface, 1/kappa if dual else kappa))

    def gram(p, q):
        mx = kx = F(0)
        for px, qx, (width, a) in zip((p.left,p.right), (q.left,q.right), weights):
            mx += width*a*moment(px,qx)
            kx += a/width*moment(derivative(px),derivative(qx))
        return kx*moment(p.y,q.y) + mx*moment(derivative(p.y),derivative(q.y))

    projection = Projection(gram, lambda mode: F(0))
    if dual:
        # Continuous piecewise Qp streams, with arbitrary exterior traces.
        # Constant and two exterior hats span the linear x traces on both cells.
        xs = [(ONE,ONE), ((1,-1),ZERO), (ZERO,(0,1))]
        for i in range(1,degree):
            xs.extend(((bubble(i),ZERO),(ZERO,bubble(i))))
        ys = [ONE, legendre(1)] + [bubble(i) for i in range(1,degree)]
        for y in ys:
            for xl,xr in xs:
                if (xl,xr,y) != (ONE,ONE,ONE):
                    projection.add(Mode(xl,xr,y))
    else:
        for mode in trial_basis(degree):
            projection.add(mode)
    return projection


def clear_caches():
    _geometry.cache_clear()
    _mirror.cache_clear()
    clear_geometry_caches()


def compliance_bounds(interface, kappa, loads, degree=6):
    """Return exact rational lower and upper bounds on C=(f,u).

    Each Mode in loads represents (left(t) or right(t))*y(y) with the local
    cell coordinate t increasing from 0 to 1. The three experiment load names
    are also accepted. Repeated calls reuse only geometry and half-block data.
    """
    a, k = F(interface), F(kappa)
    if not 0 < a < 1 or k <= 0 or not isinstance(degree,int) or degree < 2:
        raise ValueError("Require 0<interface<1, positive conductivity and integer degree >= 2")
    loads = tuple(load_family(loads) if isinstance(loads,str) else loads)
    if a == HALF:
        bounded = phase4_core.bounds(Problem(k,loads), {}, _mirror(degree), primal_value=F(0))
        if bounded["status"] == "bounded":
            return dict(lower=bounded["lower_sq"], upper=bounded["upper_sq"], route="mirror",
                        primal_dofs=bounded["primal_dofs"], flux_dofs=bounded["flux_dofs"])
    def mass(left, right, dual=False):
        x = a*moment(left.left,right.left)
        x += (1-a)*moment(left.right,right.right)/(k if dual else 1)
        return x*moment(left.y,derivative(right.y) if dual else right.y)

    lift = []
    for mode in loads:
        left = scale(primitive(mode.left),-a)
        right = plus((at(left,1),),scale(primitive(mode.right),a-1))
        lift.append(Mode(left,right,mode.y))
    raw = sum(((a*moment(p.left,q.left)+(1-a)*moment(p.right,q.right)/k)*moment(p.y,q.y)
               for p in lift for q in lift),F(0))
    primal = _geometry(a,k,degree,False)
    flux = _geometry(a,k,degree,True)
    low = primal.captured_for(lambda w: sum((mass(f,w) for f in loads),F(0)))
    gain = flux.captured_for(lambda w: -sum((mass(t,w,True) for t in lift),F(0)))
    upper = raw-gain
    if not 0 <= low <= upper:
        raise ArithmeticError("Inconsistent compliance enclosure")
    return dict(lower=low, upper=upper, route="two_patch",
                primal_dofs=len(primal.modes), flux_dofs=len(flux.modes))
