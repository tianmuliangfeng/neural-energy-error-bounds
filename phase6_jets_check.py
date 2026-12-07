"""Independent rational polynomial and composed-tanh checks of the local remainder."""

from fractions import Fraction as F
from math import factorial

from modal_core import Mode
from phase5_data import DiffusionCase
from phase5_integral import _rule
from phase6_jets import JetBounds


def poly_integral(coefficients,left,right):
    return sum(value*(right**(i+1)-left**(i+1))/(i+1) for i,value in enumerate(coefficients))


def poly_value(coefficients,x):
    return sum(value*x**i for i,value in enumerate(coefficients))


def combine(a,b,n):
    return [sum(a[i]*b[k-i] for i in range(k+1)) for k in range(n+1)]


def exp_tanh(z):
    """Exact formal Taylor quotient (exp(2z)-1)/(exp(2z)+1) at z(0)=0."""
    assert z[0]==0
    n = len(z)-1
    unit = [F(1)]+[F(0)]*n
    power = unit
    e = list(unit)
    for k in range(1,n+1):
        power = combine(power,z,n)
        e = [x+y*2**k/factorial(k) for x,y in zip(e,power)]
    t = [F(0)]
    for i in range(1,n+1):
        t.append((e[i]-sum(t[j]*e[i-j] for j in range(i)))/2)
    return t


def polynomial_remainder():
    # N=1; the two stiffness terms are products of univariate polynomials.
    # The cubic-y load is constant on each side, with a different multiplier.
    n=4
    case = DiffusionCase(F(2,5),F(7,3),(Mode((2,),(-3,),(0,1,0,1)),))
    net = dict(architecture="dense_tanh2",W1=[["1","3"]],b1=["-1/4"],
               W2=[["2"]],b2=["0"],w3=["0"],b3="1")
    obj = JetBounds(case,net,80,n)
    rule,weights,_ = _rule(n)
    norm = sum(map(abs,weights))
    # B², (B')², B, B(y)(y+y³)
    b2 = (0,0,1,-2,1)
    db2 = (1,-4,4)
    b = (0,1,-1)
    byf = (0,0,1,-1,1,-1)
    for rflag in (False,True):
        x0,x1 = (case.interface,F(1)) if rflag else (F(0),case.interface)
        a = case.kappa if rflag else F(1)
        f = -3 if rflag else 2
        y0,y1 = F(1,7),F(4,5)
        dx,dy = obj.directional((x0,x1,y0,y1),rflag)
        terms = ((a,b2,db2),(a,db2,b2),(-2*f,b,byf))
        exact = qx = qy = qxy = F(0)
        for c,px,py in terms:
            ix,iy = poly_integral(px,x0,x1),poly_integral(py,y0,y1)
            xx = (x1-x0)*sum(w*poly_value(px,x0+(x1-x0)*s) for w,s in zip(weights,rule))
            yy = (y1-y0)*sum(w*poly_value(py,y0+(y1-y0)*s) for w,s in zip(weights,rule))
            exact += c*ix*iy
            qx += c*xx*iy
            qy += c*ix*yy
            qxy += c*xx*yy
        assert 0<abs(exact-qx)<=dx and 0<abs(exact-qy)<=dy
        assert abs(exact-qxy)<=min(dx+norm*dy,norm*dx+dy)


def nested_derivative():
    # Exact coefficients at an interior point where both affine arguments vanish.
    # The physical x and y gradients contain contributions from both hidden layers.
    x0,y0 = F(1,4),F(1,3)
    case = DiffusionCase(F(1,2),2,(Mode((1,),(1,),(1,)),))
    slopes = ((1,1),(1,-2))
    second = (2,-3)
    net = dict(architecture="dense_tanh2",W1=slopes,b1=[-x0-y0,-x0+2*y0],
               W2=[second],b2=[0],w3=["5/3"],b3="4/5")
    for n in (4,8,12):
        jet = JetBounds(case,net,64,n)
        unit = [F(1)]+[F(0)]*n
        def mult(a,b):
            return combine(a,b,n)
        def scaled(a,c):
            return [v*c for v in a]
        def plus(a,b):
            return [v+w for v,w in zip(a,b)]
        def sech(t):
            return plus(unit,scaled(mult(t,t),-1))
        def series(t,slope):
            return [t,slope]+[F(0)]*(n-1)
        def bubble(t):
            return mult(t,plus(unit,scaled(t,-1)))
        for axis in (0,1):
            hx,hy = F(1,16),F(1,12)
            h = (hx,hy)[axis]
            x = series(x0,h if axis==0 else F(0))
            y = series(y0,h if axis==1 else F(0))
            t1 = [exp_tanh(series(F(0),h*w[axis])) for w in slopes]
            z = plus(scaled(t1[0],second[0]),scaled(t1[1],second[1]))
            t = exp_tanh(z)
            net_series = plus(scaled(unit,F(4,5)),scaled(t,F(5,3)))
            grad = []
            for d in range(2):
                inner = plus(scaled(sech(t1[0]),second[0]*slopes[0][d]),
                             scaled(sech(t1[1]),second[1]*slopes[1][d]))
                grad.append(scaled(mult(sech(t),inner),F(5,3)))
            bx,by = bubble(x),bubble(y)
            env = mult(bx,by)
            vx = plus(mult(mult(plus(unit,scaled(x,-2)),by),net_series),mult(env,grad[0]))
            vy = plus(mult(mult(plus(unit,scaled(y,-2)),bx),net_series),mult(env,grad[1]))
            exact = plus(plus(mult(vx,vx),mult(vy,vy)),scaled(mult(env,net_series),-2))[n]
            rect = (x0-hx/2,x0+hx/2,y0-hy/2,y0+hy/2)
            result = jet.energy_coefficient(rect,False,axis,jet.real_ranges(rect))
            assert 0<abs(exact)<=result


if __name__=="__main__":
    polynomial_remainder()
    nested_derivative()
    print("Exact polynomial quadrature errors and independent mixed tanh derivatives enclosed.")
