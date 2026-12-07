"""Directional Taylor bounds for rigorous quadrature of two-layer tanh networks.

Component k bounds |h**k * partial_s**k g / k!| everywhere on a rectangle.
Nonnegative majorants are integers on a dyadic grid; signed zeroth ranges are
retained separately through both layers to bound sech squared on saturated cells.
"""

from fractions import Fraction as F
from math import ceil, comb, floor

from phase5_data import ratio
from phase5_integral import Dyadic, _rule, tanh_bounds


def magnitude(interval):
    return max(-interval[0], interval[1])


class Majorants:
    def __init__(self, order, bits):
        self.order = order
        self.bits = bits
        self.unit = 1 << bits
        self.dy = Dyadic(bits)

    def up(self, numerator):
        return -((-numerator) >> self.bits)

    def scale(self, jet, c):
        return [self.up(c*v) for v in jet] if c else [0]

    def add(self, a, b):
        out = list(a if len(a) >= len(b) else b)
        other = b if len(a) >= len(b) else a
        for i, v in enumerate(other):
            out[i] += v
        return out

    def product(self, a, b):
        if len(a)==1:
            return self.scale(b,a[0])
        if len(b)==1:
            return self.scale(a,b[0])
        length = min(self.order+1,len(a)+len(b)-1)
        raw = [0]*length
        for i,v in enumerate(a):
            if v:
                for j in range(min(len(b),length-i)):
                    raw[i+j] += v*b[j]
        return [self.up(v) for v in raw]

    def coefficient(self, a, b, k):
        lo, hi = max(0,k+1-len(b)),min(k+1,len(a))
        return self.up(sum(a[i]*b[k-i] for i in range(lo,hi)))

    def tanh_jet(self, z, interval, max_sech):
        """Recurrences for T'=Z'(1-T²) and S=1-T². z contains majorants."""
        a = [magnitude(interval)]
        s = [max_sech]
        if len(z) == 1:
            return a,s
        for k in range(1,self.order+1):
            raw = sum(j*z[j]*s[k-j] for j in range(1,min(k+1,len(z))))
            denominator = k*self.unit
            a.append((raw+denominator-1)//denominator)
            # Convolution of an array with itself is symmetric.
            raw = 2*sum(a[j]*a[k-j] for j in range((k+1)//2))
            if k%2 == 0:
                raw += a[k//2]**2
            s.append(self.up(raw))
        return a,s


class JetBounds:
    def __init__(self,case,network,bits=80,order=12):
        if type(bits) is not int or bits<16:
            raise ValueError("At least 16 fraction bits required")
        self.case,self.order = case,order
        self.algebra = Majorants(order,bits)
        self.dy = self.algebra.dy
        self.unit = self.dy.unit
        self.remainder = _rule(order)[2]
        if network.get("architecture")!="dense_tanh2":
            raise ValueError("Expected two hidden tanh layers")
        self.first = [(tuple(map(ratio,row)),ratio(b)) for row,b in
                      zip(network["W1"],network["b1"],strict=True)]
        if not self.first or any(len(w)!=2 for w,_ in self.first):
            raise ValueError("First matrix must have two columns")
        self.first_abs = [tuple(ceil(abs(x)*self.unit) for x in w) for w,_ in self.first]
        self.second = [(self.weights(row,len(self.first)),self.dy.point(ratio(b))) for row,b in
                       zip(network["W2"],network["b2"],strict=True)]
        if not self.second:
            raise ValueError("Second matrix must have at least one row")
        self.output = self.weights(network["w3"],len(self.second)),self.dy.point(ratio(network["b3"]))
        self.endpoints = {}

    def weights(self,row,length):
        if len(row)!=length:
            raise ValueError("Inconsistent layer dimensions")
        active = []
        for i,value in enumerate(row):
            c = ratio(value)
            if c:
                interval = self.dy.point(c)
                active.append((i,interval,magnitude(interval)))
        return active

    def endpoint(self,x,upper):
        """Certified tanh endpoints at a signed dyadic argument."""
        if x not in self.endpoints:
            a,b = tanh_bounds(F(x,self.unit),bits=self.dy.bits)
            self.endpoints[x] = int(a*self.unit),int(b*self.unit)
        return self.endpoints[x][upper]

    def activation(self,argument):
        a,b = self.endpoint(argument[0],0),self.endpoint(argument[1],1)
        smallest_abs = max(0,a,-b)
        return (a,b), self.unit-(smallest_abs**2 >> self.dy.bits)

    def affine_range(self,weights,bias,ranges):
        lo,hi = bias
        for i,w,_ in weights:
            a,b = self.dy.mul(w,ranges[i])
            lo += a
            hi += b
        return lo,hi

    def blend(self,weights,jets,zero=None):
        size = max((len(jets[i]) for i,_,_ in weights),default=1)
        sums = [0]*size
        for i,_,w in weights:
            for k,v in enumerate(jets[i]):
                sums[k] += w*v
        ans = [self.algebra.up(v) for v in sums]
        if zero is not None:
            ans[0] = zero
        return ans

    def real_ranges(self,rect):
        x0,x1,y0,y1 = rect
        first = []
        for (wx,wy),b in self.first:
            ax,bx = sorted((wx*x0,wx*x1))
            ay,by = sorted((wy*y0,wy*y1))
            first.append(self.activation((floor(self.unit*(b+ax+ay)), ceil(self.unit*(b+bx+by)))))
        first_values = [interval for interval,_ in first]
        second = [self.activation(self.affine_range(row,b,first_values)) for row,b in self.second]
        out = self.affine_range(*self.output,[interval for interval,_ in second])
        return first,second,magnitude(out)

    def network_jets(self,axis,span,first,second,output_value):
        al = self.algebra
        values,dx,dy = [],[],[]
        for ((weights,_),absolute,(interval,sech)) in zip(self.first,self.first_abs,first):
            slope = ceil(abs(weights[axis])*span*self.unit)
            activation,ds = al.tanh_jet([0,slope] if slope else [0],interval,sech)
            values.append(activation)
            dx.append(al.scale(ds,absolute[0]))
            dy.append(al.scale(ds,absolute[1]))
        v2,dx2,dy2 = [],[],[]
        for (row,_),(interval,sech) in zip(self.second,second):
            z = self.blend(row,values)
            activation,ds = al.tanh_jet(z,interval,sech)
            v2.append(activation)
            dx2.append(al.product(ds,self.blend(row,dx)))
            dy2.append(al.product(ds,self.blend(row,dy)))
        row,_ = self.output
        return self.blend(row,v2,output_value),self.blend(row,dx2),self.blend(row,dy2)

    def bubbles(self,lo,hi,vary):
        half = F(1,2)
        largest = F(1,4) if lo<=half<=hi else max(lo*(1-lo),hi*(1-hi))
        derivative = max(abs(1-2*lo),abs(1-2*hi))
        b,bp = [ceil(self.unit*largest)],[ceil(self.unit*derivative)]
        if vary:
            h = hi-lo
            b.extend((ceil(self.unit*h*derivative),ceil(self.unit*h*h)))
            bp.append(ceil(2*self.unit*h))
        return b,bp

    def polynomial(self,coeff,high,step):
        """Horner-independent absolute Taylor bounds for nonnegative coordinates."""
        maximum = min(len(coeff),self.order+1) if step else min(len(coeff),1)
        return [ceil(self.unit*step**k*sum(abs(c)*comb(j,k)*high**(j-k)
                       for j,c in enumerate(coeff) if j>=k)) for k in range(maximum)] or [0]

    def energy_coefficient(self,rect,right,axis,ranges):
        x0,x1,y0,y1 = rect
        h = (x1-x0,y1-y0)[axis]
        alpha = self.case.interface
        a = self.case.kappa if right else F(1)
        lo,wi = (alpha,1-alpha) if right else (F(0),alpha)
        al = self.algebra
        bx,bdx = self.bubbles(x0,x1,axis==0)
        by,bdy = self.bubbles(y0,y1,axis==1)
        net,nx,ny = self.network_jets(axis,h,*ranges)
        env = al.product(bx,by)
        v = al.product(env,net)
        vx = al.add(al.product(al.product(bdx,by),net),al.product(env,nx))
        vy = al.add(al.product(al.product(bx,bdy),net),al.product(env,ny))
        force = [0]
        for mode in self.case.loads:
            px = self.polynomial(mode.right if right else mode.left,(x1-lo)/wi,h/wi if axis==0 else F(0))
            py = self.polynomial(mode.y,y1,h if axis==1 else F(0))
            force = al.add(force,al.product(px,py))
        gradient_sq = al.coefficient(vx,vx,self.order)+al.coefficient(vy,vy,self.order)
        return (a*gradient_sq+2*al.coefficient(force,v,self.order))/self.unit

    def directional(self,rect,right):
        x0,x1,y0,y1 = rect
        lo,hi = (self.case.interface,F(1)) if right else (F(0),self.case.interface)
        if not lo<=x0<x1<=hi or not 0<=y0<y1<=1:
            raise ValueError("Rectangle must be contained in its material")
        ranges = self.real_ranges(rect)
        factor = (x1-x0)*(y1-y0)*self.remainder
        return tuple(factor*self.energy_coefficient(rect,right,s,ranges) for s in (0,1))
