"""Independent sine-mode compliance enclosures; used only after online decisions.

For f=p(x+y-1) with rational p, compute its sine coefficient g(x) as a
polynomial. A polynomial P satisfying k²P-P''=g gives the particular
solution P/a on each segment. Add the two homogeneous Dirichlet lifts and
match the flux at the material interface. All arithmetic below is outward.
"""
from fractions import Fraction as F
from functools import cache
from math import comb

from phase7_reference import _exp_step, constant_compliance
from reference_2d import pi_bounds


UNIT = 1 << 140
ZERO = (0,0)
ONE = (UNIT,UNIT)


def enclose(x):
    z = F(x)*UNIT
    return z.numerator//z.denominator, -((-z.numerator)//z.denominator)


def plus(x,y):
    return x[0]+y[0],x[1]+y[1]


def minus(x,y):
    return x[0]-y[1],x[1]-y[0]


def times(x,y):
    products = (x[0]*y[0],x[0]*y[1],x[1]*y[0],x[1]*y[1])
    return min(products)//UNIT,-((-max(products))//UNIT)


def scale(x,n):
    return (n*x[0],n*x[1]) if n>=0 else (n*x[1],n*x[0])


def inv(x):
    if x[0]<=0:
        raise ArithmeticError("Positive interval divisor required")
    return UNIT**2//x[1],-((-UNIT**2)//x[0])


def horner(poly,x):
    v=ZERO
    for c in reversed(poly):
        v=plus(c,times(x,v))
    return v


def cheb_projection(n):
    """Independently construct (1-T_(n+1)(z)/T_(n+1)(-2))/(2+z)."""
    old, t = [1], [0,1]
    for _ in range(n):
        shifted = [0]+[2*v for v in t]
        for j,c in enumerate(old):
            shifted[j] -= c
        old,t=t,shifted
    at_minus_two=sum(c*(-2)**j for j,c in enumerate(t))
    num=[-F(c,at_minus_two) for c in t]
    num[0]+=1
    poly=[F(0)]*(len(num)-1)
    for j in reversed(range(len(poly))):
        poly[j]=num[j+1]
        num[j]-=2*poly[j]
    assert num[0]==0
    return tuple(poly),abs(at_minus_two)


def bivariate(p):
    # Coefficients of x^i y^j in p(x+y-1).
    return [[enclose(sum(p[m]*comb(m,i+j)*comb(i+j,i)*(-1)**(m-i-j)
                          for m in range(i+j,len(p))))
             for j in range(len(p)-i)] for i in range(len(p))]


def hyperbolic(e):
    e2 = times(e,e)
    den = inv(minus(ONE,e2))
    return times(plus(ONE,e2),den),times(scale(e,2),den)


@cache
def polynomial_compliance(alpha,kappa,p,cutoff,sup,dsup):
    """sup and dsup bound |p|, |p'| on [-1,1]."""
    alpha,kappa=F(alpha),F(kappa)
    b=bivariate(p)
    pi0,pi1=pi_bounds()
    pi=enclose(pi0)[0],enclose(pi1)[1]
    mats=[enclose(1),enclose(kappa)]
    inverse=[enclose(1),enclose(1/kappa)]
    xs=list(map(enclose,(0,alpha,1)))
    steps=[(enclose(l)[0],enclose(u)[1]) for l,u in map(_exp_step,(alpha,1-alpha))]
    powers=[ONE,ONE]
    moments=[[enclose((h**(j+1)-l**(j+1))/(j+1)) for j in range(2*len(p)-1)]
             for l,h in ((F(0),alpha),(alpha,F(1)))]
    total=ZERO
    for n in range(1,cutoff+1):
        powers=[times(e,r) for e,r in zip(powers,steps)]
        k=scale(pi,n)
        z=inv(k)
        z2=times(z,z)
        parity=(-1)**n
        sine=[scale(z,1-parity),scale(z,-parity)]
        for j in range(2,len(p)):
            sine.append(minus(scale(z,-parity),scale(times(z2,sine[j-2]),j*(j-1))))
        g=[]
        for column in b:
            t=ZERO
            for c,I in zip(column,sine):
                t=plus(t,times(c,I))
            g.append(scale(t,2))
        P=[ZERO]*len(p)
        for j in reversed(range(len(p))):
            t=plus(g[j],scale(P[j+2],(j+1)*(j+2))) if j+2<len(p) else g[j]
            P[j]=times(z2,t)
        vals=[horner(P,x) for x in xs]
        grads=[horner([scale(P[j],j) for j in range(1,len(p))],x) for x in xs]
        (cl,sl),(cr,sr)=map(hyperbolic,powers)
        numerator=minus(minus(times(vals[1],plus(cl,cr)),times(vals[0],sl)),times(vals[2],sr))
        trace=times(numerator,inv(plus(cl,times(mats[1],cr))))
        prod=[ZERO]*(2*len(p)-1)
        for i,x in enumerate(g):
            for j,y in enumerate(P):
                prod[i+j]=plus(prod[i+j],times(x,y))
        mode=ZERO
        for j,(ct,st) in enumerate(((cl,sl),(cr,sr))):
            bulk=ZERO
            for c,m in zip(prod,moments[j]):
                bulk=plus(bulk,times(c,m))
            I0=plus(times(k,minus(times(vals[j],ct),times(vals[j+1],st))),grads[j])
            I1=minus(times(k,minus(times(vals[j+1],ct),times(vals[j],st))),grads[j+1])
            h0=minus(trace if j else ZERO,times(vals[j],inverse[j]))
            h1=minus(ZERO if j else trace,times(vals[j+1],inverse[j]))
            mode=plus(mode,plus(times(bulk,inverse[j]),plus(times(h0,I0),times(h1,I1))))
        total=plus(total,(max(0,mode[0]),mode[1]))
    resistance=alpha+(1-alpha)/kappa
    tail=2*(2*sup+dsup)**2*resistance/(3*pi0**4*cutoff**3)
    return F(total[0],2*UNIT), F(total[1],2*UNIT)+tail


@cache
def projected_reference(alpha,kappa,load,degree,cutoff=384):
    if load=="constant":
        return constant_compliance(alpha,kappa,2048)
    if load!="reciprocal":
        raise ValueError("Unknown source")
    p,T=cheb_projection(degree)
    # |T_m|<=1, |T'_m|<=m², and z+2>=1.
    sup=1+F(1,T)
    deriv=sup+F((degree+1)**2,T)
    return polynomial_compliance(F(alpha),F(kappa),p,cutoff,sup,deriv)
