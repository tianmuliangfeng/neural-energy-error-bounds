"""Rigorous tensor cubature of the energy functional of a dense one-layer tanh net."""

from fractions import Fraction as F
from heapq import heapify,heappop,heappush
from math import ceil

from modal_core import at
from phase5_data import ratio,validate_network
from phase5_integral import Dyadic,_add,_rule,tanh_bounds


def real_geometry(x):
    return x*(1-x),1-2*x


class Cell:
    def __init__(self,case,network,right,d,point_cache):
        self.d,self.point_cache = d,point_cache
        self.lo,self.hi = (case.interface,F(1)) if right else (F(0),case.interface)
        self.a = case.kappa if right else F(1)
        self.loads = [(p.right if right else p.left,p.y) for p in case.loads]
        self.bias = ratio(network["bias"])
        self.bias_interval = d.point(self.bias)
        self.units = []
        self.coeff = []
        self.activations = {}
        for u in network["units"]:
            kink = ratio(u.get("abs_weight",0))*(1 if right else -1)
            wx,wy = ratio(u["wx"])+kink,ratio(u["wy"])
            b,c = ratio(u["bias"])-kink*case.interface,ratio(u["coefficient"])
            if c:
                self.units.append((wx,wy,b,c))
                self.coeff.append(tuple(d.point(z) for z in (c,c*wx,c*wy)))
        self.xs,self.ys,self.samples = {},{},{}

    def radius(self,rect,axis):
        x0,x1,y0,y1 = rect
        r = F(1)
        for wx,wy,b,_ in self.units:
            slope = abs((wx,wy)[axis])
            if slope:
                low = b+min(wx*x0,wx*x1)+min(wy*y0,wy*y1)
                high = b+max(wx*x0,wx*x1)+max(wy*y0,wy*y1)
                separation = max(0,low,-high)
                # Either |Im(z)|<=3/4, or its real part stays outside (-1,1).
                r = min(r,max(F(3,4),separation-1)/slope)
        return r

    def maximum(self,axis,r):
        rx,ry = (r,F(0)) if axis==0 else (F(0),r)
        ex,ey = F(1,4)+rx+rx*rx,F(1,4)+ry+ry*ry
        net = abs(self.bias)+2*sum(abs(c) for _,_,_,c in self.units)
        nx = 5*sum(abs(c*wx) for wx,_,_,c in self.units)
        ny = 5*sum(abs(c*wy) for _,wy,_,c in self.units)
        vx = (1+2*rx)*ey*net + ex*ey*nx
        vy = ex*(1+2*ry)*net + ex*ey*ny
        tmax,ymax = 1+rx/(self.hi-self.lo),1+ry
        forcing = sum(sum(abs(v)*tmax**j for j,v in enumerate(px))*
                      sum(abs(v)*ymax**j for j,v in enumerate(py)) for px,py in self.loads)
        return self.a*(vx*vx+vy*vy)+2*forcing*ex*ey*net

    def directional_errors(self,rect,n,remainder,operator_norm):
        x0,x1,y0,y1 = rect
        area = (x1-x0)*(y1-y0)
        errors = []
        for axis,length in enumerate((x1-x0,y1-y0)):
            radius = self.radius(rect,axis)
            errors.append(area*remainder*(length/radius)**n*self.maximum(axis,radius))
        ex,ey = errors
        return ((operator_norm*ex,ey) if ex < ey else (ex,operator_norm*ey))

    def sample(self,x,y):
        key = (x,y)
        if key in self.samples:
            return self.samples[key]
        d = self.d
        if x not in self.xs:
            t = (x-self.lo)/(self.hi-self.lo)
            self.xs[x] = (tuple(d.point(z) for z in real_geometry(x)),
                          [d.point(at(p,t)) for p,_ in self.loads],
                          [wx*x+b for wx,wy,b,c in self.units])
        if y not in self.ys:
            self.ys[y] = (tuple(d.point(z) for z in real_geometry(y)),
                          [d.point(at(p,y)) for _,p in self.loads],
                          [wy*y for wx,wy,b,c in self.units])
        (ex,sx),fx,zx = self.xs[x]
        (ey,sy),fy,zy = self.ys[y]
        net,nx,ny = self.bias_interval,(0,0),(0,0)
        for i,(a,b) in enumerate(zip(zx,zy)):
            z = a+b
            if (i,z) not in self.activations:
                if z not in self.point_cache:
                    low,high = tanh_bounds(z,bits=d.bits)
                    self.point_cache[z] = int(low*d.unit),int(high*d.unit)
                t = self.point_cache[z]
                sq = d.mul(t,t)
                dt = max(0,d.unit-sq[1]),min(d.unit,d.unit-sq[0])
                c,cx,cy = self.coeff[i]
                self.activations[i,z] = d.mul(c,t),d.mul(cx,dt),d.mul(cy,dt)
            val,gx,gy = self.activations[i,z]
            net,nx,ny = _add(net,val),_add(nx,gx),_add(ny,gy)
        env = d.mul(ex,ey)
        vx = _add(d.mul(d.mul(sx,ey),net),d.mul(env,nx))
        vy = _add(d.mul(d.mul(ex,sy),net),d.mul(env,ny))
        f = (0,0)
        for X,Y in zip(fx,fy):
            f = _add(f,d.mul(X,Y))
        val = _add(d.scale(_add(d.mul(vx,vx),d.mul(vy,vy)),self.a),
                   d.scale(d.mul(f,d.mul(env,net)),-2))
        self.samples[key] = val
        return val

    def integrate(self,rect,rule):
        x0,x1,y0,y1 = rect
        nodes,weights,_ = rule
        xs = [x0+(x1-x0)*s for s in nodes]
        ys = [y0+(y1-y0)*s for s in nodes]
        wx = [self.d.point((x1-x0)*w) for w in weights]
        wy = [self.d.point((y1-y0)*w) for w in weights]
        total = (0,0)
        for x,w in zip(xs,wx):
            row = (0,0)
            for y,v in zip(ys,wy):
                row = _add(row,self.d.mul(v,self.sample(x,y)))
            total = _add(total,self.d.mul(w,row))
        return total


def energy_interval(case,network,*,abs_tol=F(1,10**8),max_panels=1024,order=12,bits=80):
    """Bound F(v)=A(v,v)-2(f,v), including quadrature and node rounding.

    max_panels counts rectangles across both materials. A budget-limited
    return still encloses F(v). The node and tanh caches belong to this call.
    """
    validate_network(network)
    if network["architecture"]!="dense_tanh":
        raise ValueError("Expected dense_tanh")
    tol = ratio(abs_tol)
    if (tol<=0 or type(max_panels) is not int or max_panels<2 or
            type(bits) is not int or bits<16 or type(order) is not int):
        raise ValueError("Require positive tolerance, at least two rectangles and >=16 bits")
    d = Dyadic(bits)
    rule = _rule(order)
    norm = sum(map(abs,rule[1]))
    cache = {}
    cells = [Cell(case,network,right,d,cache) for right in (False,True)]
    def entry(i,rect):
        ex,ey = cells[i].directional_errors(rect,order,rule[2],norm)
        return -(ex+ey),i,rect,ex>=ey
    queue = [entry(i,(s.lo,s.hi,F(0),F(1))) for i,s in enumerate(cells)]
    heapify(queue)
    error = -sum(e[0] for e in queue)
    while len(queue)<max_panels and 4*error>tol:
        neg,i,(x0,x1,y0,y1),split_x = heappop(queue)
        error += neg
        if split_x:
            mid = (x0+x1)/2
            children = ((x0,mid,y0,y1),(mid,x1,y0,y1))
        else:
            mid = (y0+y1)/2
            children = ((x0,x1,y0,mid),(x0,x1,mid,y1))
        for rect in children:
            item = entry(i,rect)
            error -= item[0]
            heappush(queue,item)
    total = (0,0)
    for _,i,rect,_ in queue:
        total = _add(total,cells[i].integrate(rect,rule))
    lower,upper = F(total[0],d.unit)-error,F(total[1],d.unit)+error
    return dict(lower=lower,upper=upper,width=upper-lower,converged=upper-lower<=tol,
                panels=len(queue),nodes=sum(len(s.samples) for s in cells),tanh_points=len(cache),
                x_panels=len({(i,r[0],r[1]) for _,i,r,_ in queue}),
                y_panels=len({(r[2],r[3]) for _,i,r,_ in queue}))
