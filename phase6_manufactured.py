"""Post-decision audit by direct quadrature of the true squared gradient error.

The second, independent tanh enclosure uses a positive exponential series.
No neural cubature, directional interval jets, or computed compliance enters
the direct integral.
"""

from collections import defaultdict
from fractions import Fraction as F
from math import ceil, comb, factorial, floor

from phase5_pde_check import (
    A, B, H_LEFT, H_RIGHT, INTERFACE, deriv, exact_compliance, manufactured,
    poly_value, square, tanh_bounds, times,
)


def check_fixture(case, network):
    expected,_ = manufactured()
    required = dict(architecture="dense_tanh2", W1=[["1","0"]], b1=["0"],
                    W2=[["1"]], b2=["0"], w3=["1/3"], b3="4/5")
    if case != expected or any(network[key]!=value for key,value in required.items()):
        raise ValueError("The analytic audit is defined for the saved manufactured case")
    assert poly_value(H_LEFT,INTERFACE)==poly_value(H_RIGHT,INTERFACE)
    assert poly_value(deriv(H_LEFT),INTERFACE)==2*poly_value(deriv(H_RIGHT),INTERFACE)!=0
    return exact_compliance()


def nested_derivative_bounds(order):
    # Differentiate s using t'=1-t² and s'=(1-t²)(1-s²), where
    # t=tanh(x) and s=tanh(t). Both variables lie in [0,1].
    poly = {(0,1):1}
    bounds = [1]
    for _ in range(order):
        new = defaultdict(int)
        for (i,j),c in poly.items():
            if i:
                new[i-1,j] += i*c
                new[i+1,j] -= i*c
            if j:
                new[i,j-1] += j*c
                new[i+2,j-1] -= j*c
                new[i,j+1] -= j*c
                new[i+2,j+1] += j*c
        poly = {powers:c for powers,c in new.items() if c}
        bounds.append(sum(map(abs,poly.values())))
    return bounds


def derivative_bound(material, polynomial, order=8):
    s = nested_derivative_bounds(order+1)
    q = [abs(A)+abs(B)] + [abs(B)*v for v in s[1:]]
    envelope = [F(1,4),1,2]
    sup = []
    for n in range(order+2):
        hp = sum(abs(c)*F(factorial(i),factorial(i-n))
                 for i,c in enumerate(polynomial) if i>=n)
        sup.append(hp+sum(comb(n,j)*envelope[j]*q[n-j] for j in range(min(n,2)+1)))
    return material*sum(comb(order,j)*(sup[j+1]*sup[order-j+1]/30+sup[j]*sup[order-j]/3)
                        for j in range(order+1))


def round_interval(lo,hi,scale):
    return F(floor(lo*scale),scale), F(ceil(hi*scale),scale)


def point(x,material,p):
    # A coarse outward rounding between independent series evaluations keeps
    # nested rational denominators bounded even for large panel counts.
    grid = 10**27
    tl,tu = round_interval(*tanh_bounds(x),grid)
    tl,tu = max(F(0),tl),min(F(1),tu)
    sl = tanh_bounds(tl)[0]
    su = tanh_bounds(tu)[1]
    sl,su = round_interval(sl,su,grid)
    sl,su = max(F(0),sl),min(F(1),su)
    ql,qu = A+B*sl,A+B*su
    xl,xu = (1-tu*tu)*(1-su*su),(1-tl*tl)*(1-sl*sl)
    bubble = x*(1-x)
    hl = poly_value(p,x)
    r2 = square(bubble*ql-hl,bubble*qu-hl)
    hlp = poly_value(deriv(p),x)
    lo,hi = times(1-2*x,ql,qu)
    dr2 = square(lo+bubble*B*xl-hlp,hi+bubble*B*xu-hlp)
    return round_interval(material*(dr2[0]/30+r2[0]/3),material*(dr2[1]/30+r2[1]/3),grid)


def direct_squared_error(panels=64):
    if type(panels) is not int or panels<1:
        raise ValueError("Use a positive integer number of panels on each material")
    weights = (41,216,27,272,27,216,41)
    assert all(sum(F(w,840)*F(j,6)**k for j,w in enumerate(weights))==F(1,k+1) for k in range(8))
    lo = hi = F(0)
    for a,b,material,p in ((F(0),INTERFACE,1,H_LEFT),(INTERFACE,F(1),2,H_RIGHT)):
        h = (b-a)/panels
        values = [point(a+h*j/6,material,p) for j in range(6*panels+1)]
        for k in range(panels):
            for j,w in enumerate(weights):
                lower,upper = values[6*k+j]
                lo += h*w*lower/840
                hi += h*w*upper/840
        # Polynomial exactness and positivity bound the integral and the
        # quadrature of the degree-seven Taylor remainder separately.
        rem = 2*(b-a)*(h/2)**8*derivative_bound(material,p)/factorial(8)
        lo -= rem
        hi += rem
    return max(F(0),lo),hi
