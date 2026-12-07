"""Validated rectangular quadrature for a frozen, fully connected two-hidden-layer tanh net."""

from collections import defaultdict
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction as F
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import ceil, floor
from time import perf_counter

from modal_core import at
from phase5_data import ratio, validate_network
from phase5_integral import Dyadic, _add, _rule


ZERO = (0, 0)


class NodeTanh:
    """Evaluate tanh at dyadic interval endpoints with certified digit exponentials."""

    def __init__(self, bits):
        self.bits = bits
        self.scale = 1 << bits
        self.context = Context(prec=bits//3+14, rounding=ROUND_HALF_EVEN)
        self.factors = {}
        self.misses = 0
        self.point = lru_cache(maxsize=2048)(self._point)

    def _factor(self, shift, digit):
        key = shift, digit
        if key not in self.factors:
            # exp(-2*digit*2^shift/scale): bracket the argument and then the
            # correctly rounded exponential by its two adjacent decimals.
            ctx = self.context
            numerator = Decimal(-2*(digit << shift))
            denominator = Decimal(self.scale)
            ctx.rounding = ROUND_FLOOR
            low = ctx.divide(numerator,denominator)
            ctx.rounding = ROUND_CEILING
            high = ctx.divide(numerator,denominator)
            ctx.rounding = ROUND_HALF_EVEN
            self.factors[key] = (
                max(0,floor(self.scale*F(ctx.next_minus(ctx.exp(low))))),
                min(self.scale,ceil(self.scale*F(ctx.next_plus(ctx.exp(high))))),
            )
        return self.factors[key]

    def _point(self, number):
        self.misses += 1
        scale, bits = self.scale, self.bits
        if number == 0:
            return ZERO
        magnitude = abs(number)
        if 2*magnitude >= (bits+2)*scale:
            bounds = scale-1,scale
        else:
            lo = hi = scale
            shift = 0
            while magnitude:
                digit = magnitude & 255
                if digit:
                    el,eh = self._factor(shift,digit)
                    lo = (lo*el) >> bits
                    hi = -((-hi*eh) >> bits)
                magnitude >>= 8
                shift += 8
            bounds = scale*(scale-hi)//(scale+hi), -((-scale*(scale-lo))//(scale+lo))
        return bounds if number > 0 else (-bounds[1],-bounds[0])

    def activation(self, value):
        # The lower endpoint of the output comes from the lower input. The
        # upper endpoint must also include uncertainty from inner activations.
        return self.point(value[0])[0], self.point(value[1])[1]


def square(value, d):
    a,b = value
    low = 0 if a <= 0 <= b else min(a*a,b*b)
    return low >> d.bits,-((-max(a*a,b*b)) >> d.bits)


class NodeModel:
    def __init__(self, network, d):
        self.d = d
        self.tanh = NodeTanh(d.bits)
        self.first = [(ratio(wx),ratio(wy),ratio(b)) for (wx,wy),b in
                      zip(network['W1'],network['b1'])]
        self.w1 = [(d.point(wx),d.point(wy)) for wx,wy,_ in self.first]
        self.second = []
        self.output_bias = d.point(ratio(network['b3']))
        for row,b,c in zip(network['W2'],network['b2'],network['w3']):
            if not ratio(c):
                continue
            coefficients = [(j,d.point(ratio(w))) for j,w in enumerate(row) if ratio(w)]
            # Entire axis-only activations are reusable throughout that row or column.
            x_used = any(self.first[j][0] for j,_ in coefficients)
            y_used = any(self.first[j][1] for j,_ in coefficients)
            self.second.append((coefficients,d.point(ratio(b)),d.point(ratio(c)),x_used,y_used))
        self.xdata,self.ydata,self.axis_second = {},{},{}

    def unit(self,z,zx,zy):
        d = self.d
        t = self.tanh.activation(z)
        l,h = square(t,d)
        dt = max(0,d.unit-h),min(d.unit,d.unit-l)
        return t,d.mul(dt,zx),d.mul(dt,zy)

    def axis(self, axis, coord):
        data = self.xdata if axis==0 else self.ydata
        if coord not in data:
            d = self.d
            parts = []
            for i,(wx,wy,b) in enumerate(self.first):
                if axis==0:
                    value = d.point(wx*coord+b)
                    ready = self.unit(value,*self.w1[i]) if not wy else None
                else:
                    value = d.point(wy*coord)
                    ready = self.unit(d.point(wy*coord+b),*self.w1[i]) if not wx and wy else None
                parts.append((value,ready))
            data[coord] = d.point(coord*(1-coord)),d.point(1-2*coord),parts
        return data[coord]

    def field(self,x,y):
        d = self.d
        bx,bxp,xx = self.axis(0,x)
        by,byp,yy = self.axis(1,y)
        first = []
        for (a,px),(b,py),weights in zip(xx,yy,self.w1):
            activation = px or py
            if activation is None:
                activation = self.unit(_add(a,b),*weights)
            first.append(activation)
        net = self.output_bias
        nx,ny = ZERO,ZERO
        for i,(row,bias,output,x_used,y_used) in enumerate(self.second):
            key = None if x_used and y_used else (i,x if x_used else y if y_used else 0)
            part = self.axis_second.get(key)
            if part is None:
                z,zx,zy = bias,ZERO,ZERO
                for j,weight in row:
                    h,hx,hy = first[j]
                    z = _add(z,d.mul(h,weight))
                    zx = _add(zx,d.mul(hx,weight))
                    zy = _add(zy,d.mul(hy,weight))
                part = tuple(d.mul(output,a) for a in self.unit(z,zx,zy))
                if key is not None:
                    self.axis_second[key] = part
            net,nx,ny = _add(net,part[0]),_add(nx,part[1]),_add(ny,part[2])
        bubble = d.mul(bx,by)
        v = d.mul(bubble,net)
        vx = _add(d.mul(d.mul(bxp,by),net),d.mul(bubble,nx))
        vy = _add(d.mul(d.mul(bx,byp),net),d.mul(bubble,ny))
        return v,vx,vy


class Material:
    def __init__(self,case,right,model):
        self.model,self.d = model,model.d
        self.left,self.right = (case.interface,F(1)) if right else (F(0),case.interface)
        self.a = self.d.point(case.kappa if right else F(1))
        self.px = [p.right if right else p.left for p in case.loads]
        self.py = [p.y for p in case.loads]
        self.xloads,self.yloads = {},{}
        self.constant = None
        if all(len(p)<=1 for p in self.px+self.py):
            self.constant = self.d.point(sum((p[0]*q[0] for p,q in zip(self.px,self.py) if p and q),F(0)))

    def forcing(self,x,y):
        if self.constant is not None:
            return self.constant
        if x not in self.xloads:
            t = (x-self.left)/(self.right-self.left)
            self.xloads[x] = [self.d.point(at(p,t)) for p in self.px]
        if y not in self.yloads:
            self.yloads[y] = [self.d.point(at(p,y)) for p in self.py]
        f = ZERO
        for px,py in zip(self.xloads[x],self.yloads[y]):
            f = _add(f,self.d.mul(px,py))
        return f

    def sample(self,x,y):
        d = self.d
        v,vx,vy = self.model.field(x,y)
        en = d.mul(self.a,_add(square(vx,d),square(vy,d)))
        load = d.mul(v,self.forcing(x,y))
        return en[0]-2*load[1],en[1]-2*load[0]


def children(rect,split_x):
    x0,x1,y0,y1 = rect
    if split_x:
        mid = (x0+x1)/2
        return (x0,mid,y0,y1),(mid,x1,y0,y1)
    mid = (y0+y1)/2
    return (x0,x1,y0,mid),(x0,x1,mid,y1)


def mesh(case,jets,norm,target,budget,strategy,state=None):
    def entry(rect,right):
        ex,ey = jets.directional(rect,right)
        if ex < ey:
            ex *= norm
        else:
            ey *= norm
        return -(ex+ey),right,rect,ex,ey

    if state is None:
        items = [entry((F(0),case.interface,F(0),F(1)),False),
                 entry((case.interface,F(1),F(0),F(1)),True)]
        heapify(items)
        error = -sum(i[0] for i in items)
        evaluated = 2
    else:
        items,error,evaluated = state
    while 2*error>target and len(items)<budget:
        if strategy=='adaptive':
            neg,right,rect,ex,ey = heappop(items)
            error += neg
            for child in children(rect,ex>=ey):
                item = entry(child,right)
                heappush(items,item)
                error -= item[0]
            evaluated += 2
        else:
            if 2*len(items)>budget:
                break
            split_x = sum(i[3] for i in items)>=sum(i[4] for i in items)
            items = [entry(child,right) for _,right,rect,_,_ in items
                     for child in children(rect,split_x)]
            error = -sum(i[0] for i in items)
            evaluated += len(items)
    return items,error,evaluated


def quadrature(items,rule,materials):
    """Group by material and x, releasing point caches once the row is complete."""
    nodes,weights,_ = rule
    d = materials[0].d
    grids = {}
    def rule_on(left,right):
        if (left,right) not in grids:
            length = right-left
            grids[left,right] = [(left+s*length,d.point(w*length)) for s,w in zip(nodes,weights)]
        return grids[left,right]

    rows = [defaultdict(list),defaultdict(list)]
    for _,right,(x0,x1,y0,y1),_,_ in items:
        ys = rule_on(y0,y1)
        for x,wx in rule_on(x0,x1):
            rows[right][x].append((wx,ys))
    total = ZERO
    count = 0
    for material,table in zip(materials,rows):
        for x,panels in sorted(table.items()):
            points = {}
            for wx,ys in panels:
                row = ZERO
                for y,wy in ys:
                    if y not in points:
                        points[y] = material.sample(x,y)
                    row = _add(row,d.mul(wy,points[y]))
                total = _add(total,d.mul(wx,row))
            count += len(points)
    return total,count


def energy_interval(case,network,*,abs_tol=F(1,10**6),max_panels=4096,order=12,bits=80,strategy='adaptive'):
    """Return a rigorous interval, including when the requested width exceeds the budget."""
    from phase6_jets import JetBounds

    validate_network(network)
    if network['architecture']!='dense_tanh2' or strategy not in ('adaptive','uniform'):
        raise ValueError("Expected a two-hidden-layer model and adaptive/uniform strategy")
    target = ratio(abs_tol)
    if target<=0 or type(max_panels) is not int or max_panels<2 or type(bits) is not int or bits<16:
        raise ValueError("Use a positive width, at least two panels and at least 16 fractional bits")
    if type(order) is not int:
        raise ValueError("Use an integer interpolation order")
    start = perf_counter()
    d,rule = Dyadic(bits),_rule(order)
    model = NodeModel(network,d)
    jets = JetBounds(case,network,bits,order)
    materials = [Material(case,s,model) for s in (False,True)]
    norm = sum(map(abs,rule[1]))
    mesh_time = perf_counter()-start
    quadrature_time,node_visits = 0.0,0
    analytic_target,state = target,None
    while True:
        start = perf_counter()
        state = mesh(case,jets,norm,analytic_target,max_panels,strategy,state)
        items,error,visits = state
        mesh_end = perf_counter()
        (a,b),nodes = quadrature(items,rule,materials)
        mesh_time += mesh_end-start
        quadrature_time += perf_counter()-mesh_end
        node_visits += nodes
        qlo,qhi = F(a,d.unit),F(b,d.unit)
        lo,hi = qlo-error,qhi+error
        if hi-lo<=target:
            reason = 'requested_width'
            break
        if 2*error>analytic_target:
            reason = 'panel_budget'
            break
        analytic_target = target-(qhi-qlo)
        if analytic_target<=0:
            reason = 'rounding_width'
            break
    return dict(lower=lo,upper=hi,width=hi-lo,converged=hi-lo<=target,panels=len(items),nodes=nodes,
                tanh_points=model.tanh.misses,truncation_radius=error,quadrature_width=qhi-qlo,
                bound_evaluations=visits,node_evaluations=node_visits,stop_reason=reason,
                mesh_seconds=mesh_time,quadrature_seconds=quadrature_time)
