"""Rigorous one-dimensional product quadrature for separable tanh predictors."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction as F
from functools import cache
from heapq import heapify, heappop, heappush
from itertools import combinations_with_replacement
from math import ceil, floor

from modal_core import ONE, at, multiply, primitive


def _exact(x):
    if isinstance(x, (float, bool)):
        raise ValueError("Supply exact integers or rational strings for the network")
    return F(x)


def tanh_bounds(value, *, bits=80):
    """Enclose tanh at an exact rational point by outward dyadic endpoints."""
    x = _exact(value)
    if bits < 16:
        raise ValueError("Use at least 16 fractional bits")
    if not x:
        return F(0), F(0)
    grid = 1 << bits
    t = -2*abs(x)
    if t <= -bits-2:
        lo, hi = F(grid-1, grid), F(1)
    else:
        ctx = Context(prec=bits//3+12, rounding=ROUND_FLOOR)
        n, d = Decimal(t.numerator), Decimal(t.denominator)
        a = ctx.divide(n, d)
        ctx.rounding = ROUND_CEILING
        b = ctx.divide(n, d)
        ctx.rounding = ROUND_HALF_EVEN
        el = max(F(0), F(ctx.next_minus(ctx.exp(a))))
        eh = min(F(1), F(ctx.next_plus(ctx.exp(b))))
        lo = F(floor(grid*(1-eh)/(1+eh)), grid)
        hi = F(ceil(grid*(1-el)/(1+el)), grid)
    return (lo, hi) if x > 0 else (-hi, -lo)


class Dyadic:
    """Closed intervals, represented by pairs of integers on a fixed grid."""

    def __init__(self, bits):
        self.unit = 1 << bits
        self.bits = bits

    def point(self, x):
        q = self.unit*x
        return floor(q), ceil(q)

    def mul(self, a, b):
        products = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
        return min(products) >> self.bits, -((-max(products)) >> self.bits)

    def scale(self, x, q):
        a, b = x if q >= 0 else (x[1], x[0])
        return floor(a*q), ceil(b*q)


def _add(a, b):
    return a[0]+b[0], a[1]+b[1]


@cache
def _rule(n):
    """Closed interpolatory rule and the exact integral of its absolute nodal product."""
    if not 4 <= n <= 24:
        raise ValueError("Use between 4 and 24 interpolation nodes")
    nodes = tuple(F(i,n-1) for i in range(n))
    nodal = ONE
    for root in nodes:
        nodal = multiply(nodal, (-root, F(1)))
    integral = primitive(nodal)
    remainder = sum(abs(at(integral,b)-at(integral,a)) for a,b in zip(nodes,nodes[1:]))
    weights = []
    for i, xi in enumerate(nodes):
        poly = ONE
        denom = F(1)
        for j, xj in enumerate(nodes):
            if j != i:
                poly = multiply(poly, (-xj, F(1)))
                denom *= xi-xj
        weights.append(at(primitive(poly),F(1))/denom)
    return nodes, tuple(weights), remainder


def clear_caches():
    """Only the order-dependent rational interpolation rule survives a call."""
    _rule.cache_clear()


def _network(network):
    if network.get("architecture") != "separable_tanh":
        raise ValueError("Expected a separable_tanh predictor")
    payload = network["x_features"], network["y_features"]
    totals = {}
    for term in network["terms"]:
        i, j = term["ix"], term["iy"]
        if any(type(t) is not int or not 0 <= t < len(p) for t,p in zip((i,j),payload)):
            raise ValueError("Invalid feature index in a network term")
        totals[i,j] = totals.get((i,j), F(0)) + _exact(term["coefficient"])
    terms = [(i,j,c) for (i,j), c in totals.items() if c]
    chosen = [sorted({row[dim] for row in terms}) for dim in range(2)]
    factors = []
    for dim, selected in enumerate(chosen):
        features = []
        for i in selected:
            obj = payload[dim][i]
            if obj is None:
                features.append(None)
                continue
            if (not isinstance(obj, dict) or not {"weight","bias"} <= obj.keys()
                    or not obj.keys() <= {"weight","bias","abs_weight"}):
                raise ValueError("A separable feature requires weight, bias and optional x abs_weight")
            w, b, v = (_exact(obj.get(k, 0)) for k in ("weight","bias","abs_weight"))
            if dim and v:
                raise ValueError("The optional interface kink is defined only on x")
            features.append((w,b,v))
        factors.append(features)
    return factors, [(chosen[0].index(i),chosen[1].index(j),c) for i,j,c in terms]


class Axis:
    def __init__(self, left, right, features, polynomials, rule, numbers, point_cache):
        self.left, self.right = left, right
        self.features = features
        self.polys = tuple(dict.fromkeys(polynomials))
        self.pairs = tuple(combinations_with_replacement(range(len(features)),2))
        self.rule, self.dy, self.tanh = rule, numbers, point_cache
        self.max_weight = max((abs(f[0]) for f in features if f), default=F(0))
        self.max_poly_degree = max((len(p)-1 for p in self.polys), default=0)
        self.entries = ([("m",i,j) for i,j in self.pairs] + [("k",i,j) for i,j in self.pairs]
                        + [("b",i,p) for i in range(len(features)) for p in self.polys])
        self.buffer = {key: (0,0) for key in self.entries}
        self.samples = {}
        self.npanels = 0

    def error(self, left, right):
        """Uniform absolute remainder bound for each entry on one panel."""
        n = len(self.rule[0])
        if not self.max_weight and n > max(4,self.max_poly_degree+2):
            return F(0)
        radius = F(1)
        for feature in self.features:
            if feature and feature[0]:
                w,b = feature
                center = -b/w
                dist = max(F(0),left-center,center-right)
                radius = min(radius,max(F(3,4)/abs(w),dist-1/abs(w)))
        polymax = max((sum(abs(c)*(1+radius/(self.right-self.left))**i
                           for i,c in enumerate(p)) for p in self.polys), default=F(0))
        bub = (1+radius)**2
        phi = 2*bub
        slope = 2*(1+2*radius) + 5*self.max_weight*bub
        maximum = max(phi*phi, slope*slope, phi*polymax)
        span = right-left
        return span*self.rule[2]*(span/radius)**n*maximum

    def sample(self, x):
        if x in self.samples:
            return self.samples[x]
        d = self.dy
        bubble, slope = x*(1-x), 1-2*x
        f, g = [], []
        for feature in self.features:
            if feature is None:
                f.append(d.point(bubble))
                g.append(d.point(slope))
            else:
                w,b = feature
                z = w*x+b
                if z not in self.tanh:
                    lo, hi = tanh_bounds(z, bits=d.bits)
                    self.tanh[z] = floor(lo*d.unit), ceil(hi*d.unit)
                t = self.tanh[z]
                square = d.mul(t,t)
                sech = (max(0,d.unit-square[1]), min(d.unit,d.unit-square[0]))
                f.append(d.scale(t,bubble))
                g.append(_add(d.scale(t,slope), d.scale(sech,bubble*w)))
        t = (x-self.left)/(self.right-self.left)
        forcings = {p:d.point(at(p,t)) for p in self.polys}
        values = ([d.mul(f[i],f[j]) for i,j in self.pairs]
                  + [d.mul(g[i],g[j]) for i,j in self.pairs]
                  + [d.mul(a,forcings[p]) for a in f for p in self.polys])
        self.samples[x] = values
        return values

    def integrate(self, left, right, err):
        nodes, weights, _ = self.rule
        span = right-left
        acc = [(0,0)]*len(self.entries)
        for u, weight in zip(nodes,weights):
            samples = self.sample(left+span*u)
            multiplier = self.dy.point(span*weight)
            acc = [_add(a,self.dy.mul(multiplier,y)) for a,y in zip(acc,samples)]
        bound = ceil(err*self.dy.unit)
        for key,(a,b) in zip(self.entries,acc):
            self.buffer[key] = _add(self.buffer[key],(a-bound,b+bound))
        self.npanels += 1

    def intersect_real_bounds(self):
        """Even a panel cap at the root cannot exceed real integrand magnitudes."""
        width = self.right - self.left
        for key, (a, b) in self.buffer.items():
            kind, i, j = key
            if kind == "m":
                maximum = F(1,16)
            elif kind == "k":
                wi = abs(self.features[i][0]) if self.features[i] else F(0)
                wj = abs(self.features[j][0]) if self.features[j] else F(0)
                maximum = (1+wi/4)*(1+wj/4)
            else:
                maximum = sum(map(abs,j))/4 if j else F(0)
            limit = ceil(self.dy.unit*width*maximum)
            a = max(a, 0 if kind != "b" and i == j else -limit)
            b = min(b, limit)
            if a > b:
                raise ArithmeticError("Analytic quadrature and real integrand bounds disagree")
            self.buffer[key] = a, b


def _panel_plan(axes, eps, budget):
    queue = []
    for i, axis in enumerate(axes):
        a,b = axis.left,axis.right
        err = axis.error(a,b)
        queue.append((-err/(b-a),i,a,b,err))
    heapify(queue)
    while len(queue) < budget and -queue[0][0] > eps:
        _,i,a,b,_ = heappop(queue)
        mid = (a+b)/2
        for left,right in ((a,mid),(mid,b)):
            err = axes[i].error(left,right)
            heappush(queue,(-err/(right-left),i,left,right,err))
    return queue


def energy_interval(problem, network, *, abs_tol=F(1,10**8), max_panels=1024, order=12, bits=80):
    """Enclose F(v)=A(v,v)-2(f,v); abs_tol is a desired total interval width.

    max_panels is shared between the two x intervals and the whole y interval.
    Even a budget-limited result is an enclosure. No values of u are queried.
    """
    beta = F(getattr(problem,"interface",F(1,2)))
    kappa = F(problem.kappa)
    abs_tol = _exact(abs_tol)
    if not 0 < beta < 1 or kappa <= 0 or abs_tol <= 0:
        raise ValueError("An interior interface, positive material and tolerance are required")
    if type(max_panels) is not int or max_panels < 3 or type(bits) is not int or bits < 16:
        raise ValueError("Use at least three panels and 16 fractional bits")
    (xf,yf), terms = _network(network)
    if not terms:
        return dict(lower=F(0),upper=F(0),width=F(0),converged=True,panels=0,
                    x_panels=0,y_panels=0,tanh_points=0,nodes=0)
    d, rule, point_cache = Dyadic(bits), _rule(order), {}
    loads = tuple(problem.loads)
    axes = []
    for side,a,b,sign in (("left",F(0),beta,-1),("right",beta,F(1),1)):
        features = [None if f is None else (f[0]+sign*f[2],f[1]-sign*f[2]*beta) for f in xf]
        axes.append(Axis(a,b,features,[getattr(p,side) for p in loads],rule,d,point_cache))
    axes.append(Axis(F(0),F(1),[None if f is None else f[:2] for f in yf],
                     [p.y for p in loads],rule,d,point_cache))
    coef = sum(abs(c) for _,_,c in terms)
    highest = max(axis.max_weight for axis in axes)
    load_size = sum(max(sum(map(abs,p.left)),sum(map(abs,p.right)))*
                    sum(map(abs,p.y)) for p in loads)
    # Tighter one-dimensional work targets keep cancellation in the final
    # contraction manageable. Final success always tests the actual enclosure.
    eps = abs_tol/(32*(1+kappa)*(1+coef)**2*(1+highest)**2*(1+load_size))
    for _,i,a,b,err in _panel_plan(axes,eps,max_panels):
        axes[i].integrate(a,b,err)
    for axis in axes:
        axis.intersect_real_bounds()
    value = (0,0)
    Y = axes[2].buffer
    for side,k,X in (("left",F(1),axes[0].buffer),("right",kappa,axes[1].buffer)):
        for n,(i,j,c) in enumerate(terms):
            for m in range(n+1):
                ii,jj,cc = terms[m]
                ip = min(i,ii),max(i,ii)
                jp = min(j,jj),max(j,jj)
                energy = _add(d.mul(X["k",*ip],Y["m",*jp]),d.mul(X["m",*ip],Y["k",*jp]))
                value = _add(value,d.scale(energy,k*c*cc*(1 if m == n else 2)))
            for p in loads:
                work = d.mul(X["b",i,getattr(p,side)],Y["b",j,p.y])
                value = _add(value,d.scale(work,-2*c))
    lo,hi = (F(n,d.unit) for n in value)
    return dict(lower=lo,upper=hi,width=hi-lo,converged=hi-lo<=abs_tol,
                panels=sum(x.npanels for x in axes),x_panels=axes[0].npanels+axes[1].npanels,
                y_panels=axes[2].npanels,tanh_points=len(point_cache),
                nodes=sum(len(axis.samples) for axis in axes))
