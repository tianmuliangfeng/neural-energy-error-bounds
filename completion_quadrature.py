"""Validated adaptive tensor-product integration at snapped Gauss nodes.

Hermite interpolation supplies rigorous error bounds for these *rational*
nodes even if the floating-point node proposals were very inaccurate.
"""
from fractions import Fraction as F
from functools import cache
from heapq import heappop, heappush
from math import ceil, cos, pi
from time import perf_counter

from modal_core import at, derivative, multiply, plus, primitive, scale
from phase5_data import DiffusionCase, ratio
from phase5_integral import Dyadic, tanh_bounds
from phase6_integral import NodeTanh, children
from phase8_cert import ResistanceJets, mapped, metric


def integral(p):
    return at(primitive(p),1)


@cache
def hermite_rule(n):
    if type(n) is not int or not 2<=n<=10:
        raise ValueError("Two to ten quadrature nodes per axis are supported")
    grid = 1<<40
    nodes = []
    for i in range(n):
        z = cos(pi*(i+.75)/(n+.5))
        for _ in range(10):
            a,b = 1.,z
            for j in range(2,n+1):
                a,b = b,((2*j-1)*z*b-(j-1)*a)/j
            z -= b*(z*z-1)/(n*(z*b-a))
        nodes.append(F(round((1+z)*grid/2),grid))
    nodes.sort()
    if len(set(nodes))!=n or not 0<nodes[0]<nodes[-1]<1:
        raise ArithmeticError("Invalid quadrature node proposals")
    nodal = (F(1),)
    for x in nodes:
        nodal = multiply(nodal,(-x,1))
    weights,deriv_weights = [],[]
    for i,x in enumerate(nodes):
        basis = (F(1),)
        for j,y in enumerate(nodes):
            if j!=i:
                basis = multiply(basis,(-y/(x-y),1/(x-y)))
        sq = multiply(basis,basis)
        linear = multiply(sq,(-x,1))
        adj = 2*at(derivative(basis),x)
        weights.append(integral(plus(sq,scale(linear,-adj))))
        deriv_weights.append(integral(linear))
    if min(weights)<=0 or sum(weights)!=1:
        raise ArithmeticError("Require positive Hermite value weights summing to one")
    # In 1D: |I(g)-sum A_i g(x_i)| <= b ||g'|| + h ||g^(2n)/(2n)!||.
    return tuple(nodes),tuple(weights),sum(map(abs,deriv_weights)),integral(multiply(nodal,nodal))


class AuditJets(ResistanceJets):
    def __init__(self,case,network,bits,n,coefficients,tanh,rule):
        super().__init__(case,network,bits,2*n,coefficients)
        self.activation_engine = tanh
        self.b, self.h = rule[2:]
        self.force_cache={}

    def activation(self,argument):
        a,b = self.activation_engine.activation(argument)
        s = max(0,a,-b)
        return (a,b), self.unit-(s*s>>self.dy.bits)

    def forcing_jet(self,rect,right,axis):
        if len(self.case.loads)==1 and self.case.loads[0].left==(1,) and self.case.loads[0].right==(1,) and self.case.loads[0].y==(1,):
            return [self.unit]
        x0,x1,y0,y1=rect
        lo,span=(self.case.interface,1-self.case.interface) if right else (0,self.case.interface)
        xy=(((x1-lo)/span,(x1-x0)/span if axis==0 else 0),(y1,y1-y0 if axis==1 else 0))
        force=[0]
        for m in self.case.loads:
            terms=[]
            for coeff,(hi,h) in zip((m.right if right else m.left,m.y),xy):
                key=coeff,hi,h
                if key not in self.force_cache:
                    self.force_cache[key]=self.polynomial(coeff,hi,h)
                terms.append(self.force_cache[key])
            force=self.algebra.add(force,self.algebra.product(*terms))
        return force

    def directional(self,rect,right):
        ranges=self.real_ranges(rect)
        x0,x1,y0,y1=rect
        area=(x1-x0)*(y1-y0)
        al=self.algebra
        cx,cy,j=self.coefficients[right]
        errors=[]
        for axis,h in enumerate((x1-x0,y1-y0)):
            bx,dx=self.bubbles(x0,x1,axis==0)
            by,dy=self.bubbles(y0,y1,axis==1)
            net,nx,ny=self.network_jets(axis,h,*ranges)
            b=al.product(bx,by)
            v=al.product(b,net)
            vx=al.add(al.product(al.product(dx,by),net),al.product(b,nx))
            vy=al.add(al.product(al.product(bx,dy),net),al.product(b,ny))
            f=self.forcing_jet(rect,right,axis)
            def density(k):
                return cx*al.coefficient(vx,vx,k)+cy*al.coefficient(vy,vy,k)+2*j*al.coefficient(f,v,k)
            errors.append(area*(self.h*density(self.order)+self.b*density(1))/self.unit)
        return errors


class IntegerModel:
    """One dyadic centre per arithmetic operation; a proven global field error.

    The envelope tracked by ErrorAlgebra is uniform in the input point.
    The sampler checks the only data-dependent width (certified tanh).
    """
    def __init__(self,net,bits,tanh):
        self.bits,self.unit,self.tanh = bits,1<<bits,tanh
        self.first = [(self.integer(p),self.integer(q),self.integer(b))
                      for (p,q),b in zip(net["W1"],net["b1"])]
        self.second = [([self.integer(x) for x in row],self.integer(b),self.integer(c))
                       for row,b,c in zip(net["W2"],net["b2"],net["w3"]) if ratio(c)]
        self.bias = self.integer(net["b3"])
        self.xdata,self.ydata = {},{}
        self.errors = field_errors(net,bits)

    def integer(self,x):
        return (ratio(x)*self.unit).__floor__()

    def axis(self,t,axis):
        store = self.xdata if axis==0 else self.ydata
        if t not in store:
            coord = self.integer(t)
            b,unit = self.bits,self.unit
            terms = [((p*coord)>>b)+bias if axis==0 else (q*coord)>>b for p,q,bias in self.first]
            ready = [self.activation(((p*coord)>>b)+bias if axis==0 else ((q*coord)>>b)+bias)
                     if (not q if axis==0 else (not p and q)) else None for p,q,bias in self.first]
            store[t] = ((coord*(unit-coord))>>b,unit-2*coord,terms,ready)
        return store[t]

    def activation(self,z):
        lo,hi = self.tanh.point(z)
        if hi-lo>64:
            # At very high precision a long digit product can accumulate more
            # than 64 ulps. Evaluate the point exponentially instead.
            lower,upper=tanh_bounds(F(z,self.unit),bits=self.bits)
            lo,hi=int(lower*self.unit),int(upper*self.unit)
            if hi-lo>64:
                raise ArithmeticError("Activation rounding budget exceeded")
        return lo,self.unit-(lo*lo>>self.bits)

    def field(self,x,y):
        b=self.bits
        bx,dbx,xx,rx=self.axis(x,0)
        by,dby,yy,ry=self.axis(y,1)
        first=[]
        for j,(p,q,_) in enumerate(self.first):
            t,dt=rx[j] or ry[j] or self.activation(xx[j]+yy[j])
            first.append((t,(dt*p)>>b,(dt*q)>>b))
        value,dx,dy=self.bias,0,0
        for row,bias,c in self.second:
            z,zx,zy=bias,0,0
            for w,(t,tx,ty) in zip(row,first):
                z+=(w*t)>>b
                zx+=(w*tx)>>b
                zy+=(w*ty)>>b
            t,dt=self.activation(z)
            value+=(c*t)>>b
            dx+=(c*((dt*zx)>>b))>>b
            dy+=(c*((dt*zy)>>b))>>b
        bubble=(bx*by)>>b
        return (bubble*value>>b, (((dbx*by>>b)*value)>>b)+(bubble*dx>>b),
                (((bx*dby>>b)*value)>>b)+(bubble*dy>>b))


class ErrorAlgebra:
    """(max magnitude of ideal operand, max centre error), in integer ulps."""
    def __init__(self,bits):
        self.unit=1<<bits

    def param(self,x):
        scaled=ratio(x)*self.unit
        return ceil(abs(scaled)),int(scaled.denominator!=1)

    def add(self,*args):
        return sum(p for p,_ in args),sum(e for _,e in args)

    def mul(self,x,y):
        a,p=x; b,q=y; u=self.unit
        return (a*b+u-1)//u, 1+(a*q+b*p+p*q+u-1)//u

    def act(self,z):
        t=(self.unit,z[1]+64)
        return t,(self.unit,self.mul(t,t)[1])


def field_errors(net,bits):
    al=ErrorAlgebra(bits)
    z=(al.unit,1)
    bubble1=(al.unit//4,al.mul(z,z)[1])
    derivative1=(al.unit,2)
    first=[]
    for (p,q),b in zip(net["W1"],net["b1"]):
        p,q=al.param(p),al.param(q)
        t,dt=al.act(al.add(al.mul(p,z),al.mul(q,z),al.param(b)))
        first.append((t,al.mul(dt,p),al.mul(dt,q)))
    net0,nx,ny=al.param(net["b3"]),(0,0),(0,0)
    for row,b,c in zip(net["W2"],net["b2"],net["w3"]):
        if not ratio(c):
            continue
        c=al.param(c)
        wt=list(map(al.param,row))
        sums=[al.add(*(al.mul(a,part[j]) for a,part in zip(wt,first))) for j in range(3)]
        t,dt=al.act(al.add(al.param(b),sums[0]))
        net0=al.add(net0,al.mul(c,t))
        nx=al.add(nx,al.mul(c,al.mul(dt,sums[1])))
        ny=al.add(ny,al.mul(c,al.mul(dt,sums[2])))
    env=al.mul(bubble1,bubble1)
    term=al.mul(al.mul(derivative1,bubble1),net0)
    return [v[1] for v in (al.mul(env,net0),al.add(term,al.mul(env,nx)),al.add(term,al.mul(env,ny)))]


class Integration:
    def __init__(self,case,net,coordinate,*,bits=70,n=6):
        if type(bits)!=int or bits<32:
            raise ValueError("At least 32 fractional bits required")
        if coordinate not in ("physical","resistance"):
            raise ValueError("Unsupported coordinate")
        self.dy=Dyadic(bits)
        self.unit=self.dy.unit
        self.weights_rule=hermite_rule(n)
        activation=NodeTanh(bits)
        self.model=IntegerModel(net,bits,activation)
        if coordinate=="resistance":
            geometry=DiffusionCase(mapped(case,case.interface),case.kappa,case.loads)
            coeffs=[metric(case,r) for r in (False,True)]
        else:
            geometry=case
            coeffs=[(a,a,F(1)) for a in (F(1),case.kappa)]
        self.jets=AuditJets(geometry,net,bits,n,coeffs,activation,self.weights_rule)
        self.geom=geometry
        self.coeffs=[tuple(self.dy.point(c) for c in row) for row in coeffs]
        self.xforces,self.yforces={},{}
        self.grids={}
        self.queue=[]
        self.mesh_visits=self.nodes=self.quad_panels=0
        self.mesh_seconds=self.quad_seconds=0.
        self.measured={}
        self.radius=F(0)
        for r,(lo,hi) in enumerate(((F(0),geometry.interface),(geometry.interface,F(1)))):
            self.insert((lo,hi,F(0),F(1)),bool(r))

    def insert(self,rect,right):
        ex,ey=self.jets.directional(rect,right)
        # Quantise analytic radii upward; prevents denominator growth in a long heap.
        ex,ey=F(ceil(ex*self.unit),self.unit),F(ceil(ey*self.unit),self.unit)
        heappush(self.queue,(-(ex+ey),right,rect,ex>=ey))
        self.radius+=ex+ey
        self.mesh_visits+=1

    def uniform_level(self,level):
        """A fair mesh for the convergence path, bisected in both directions."""
        self.measured.clear()
        self.queue.clear()
        self.radius=F(0)
        count=1<<level
        for side,(lo,hi) in enumerate(((F(0),self.geom.interface),(self.geom.interface,F(1)))):
            for i in range(count):
                l,r=lo+(hi-lo)*i/count,lo+(hi-lo)*(i+1)/count
                for j in range(count):
                    self.insert((l,r,F(j,count),F(j+1,count)),bool(side))

    def axis_grid(self,l,r):
        if (l,r) not in self.grids:
            ns,ws=self.weights_rule[:2]
            self.grids[l,r]=[(l+(r-l)*x,self.dy.point((r-l)*w)) for x,w in zip(ns,ws)]
        return self.grids[l,r]

    def force(self,x,y,right):
        loads=self.geom.loads
        if len(loads)==1 and loads[0].left==(1,) and loads[0].right==(1,) and loads[0].y==(1,):
            return self.unit,self.unit
        key=right,x
        if key not in self.xforces:
            alpha=self.geom.interface
            coord=(x-alpha)/(1-alpha) if right else x/alpha
            self.xforces[key]=[self.dy.point(at(m.right if right else m.left,coord)) for m in loads]
        if y not in self.yforces:
            self.yforces[y]=[self.dy.point(at(m.y,y)) for m in loads]
        lo=hi=0
        for a,b in zip(self.xforces[key],self.yforces[y]):
            l,h=self.dy.mul(a,b)
            lo+=l; hi+=h
        return lo,hi

    def panel(self,rect,right):
        d=self.dy
        cx,cy,jac=self.coeffs[right]
        x0,x1,y0,y1=rect
        xs,ys=self.axis_grid(x0,x1),self.axis_grid(y0,y1)
        lo=hi=0
        e0,ex,ey=self.model.errors
        for x,wx in xs:
            rowl=rowh=0
            for y,wy in ys:
                v,vs,vt=self.model.field(x,y)
                fx=d.mul(cx,square_range(vs,ex,d.bits))
                fy=d.mul(cy,square_range(vt,ey,d.bits))
                load=d.mul(jac,d.mul(self.force(x,y,right),(v-e0,v+e0)))
                nl,nu=d.mul(wy,(fx[0]+fy[0]-2*load[1],fx[1]+fy[1]-2*load[0]))
                rowl+=nl; rowh+=nu
            l,h=d.mul(wx,(rowl,rowh))
            lo+=l;hi+=h
        self.nodes+=len(xs)*len(ys)
        self.quad_panels+=1
        return lo,hi

    def tighten(self,width,cap):
        start=perf_counter()
        while 2*self.radius>width and len(self.queue)<cap:
            neg,r,rect,axis=heappop(self.queue)
            self.measured.pop((r,rect),None)
            self.radius+=neg
            for child in children(rect,axis):
                self.insert(child,r)
        self.mesh_seconds+=perf_counter()-start
        start=perf_counter()
        lo=hi=0
        for _,r,rect,_ in self.queue:
            key=r,rect
            if key not in self.measured:
                self.measured[key]=self.panel(rect,r)
            l,h=self.measured[key];lo+=l;hi+=h
        self.quad_seconds+=perf_counter()-start
        return F(lo,self.unit)-self.radius,F(hi,self.unit)+self.radius


def square_range(x,radius,bits):
    lo,hi=x-radius,x+radius
    return (0 if lo<=0<=hi else min(lo*lo,hi*hi)>>bits), -((-max(lo*lo,hi*hi))>>bits)
