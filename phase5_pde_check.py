"""Manufactured asymmetric diffusion problem and independent tanh error enclosure.

The error audit directly integrates |grad(v-u)|², with analytic y integration
and certified one-dimensional positive quadrature. Its computation does
not use the compliance, the neural energy integrator or any Fourier solution.
"""

import argparse
from fractions import Fraction as F
from math import ceil, comb, factorial, floor

from modal_core import Mode, ONE, affine, scale
from phase5_data import DiffusionCase, validate_network
from phase5_pde import compliance_bounds


INTERFACE = F(1,3)
H_LEFT = (F(0),F(1),F(-1))
H_RIGHT = (F(1,12),F(2,3),F(-3,4))
A, B = F(4,5), F(1,3)


def manufactured():
    """u=H(x)y(1-y), with continuous trace and nonzero continuous normal flux."""
    loads = (
        Mode((2,), (3,), (0,1,-1)),
        Mode(scale(affine(H_LEFT,0,INTERFACE),2),
             scale(affine(H_RIGHT,INTERFACE,1-INTERFACE),4), ONE),
    )
    net = dict(architecture="separable_tanh",x_features=[None,dict(weight="1",bias="0")],
               y_features=[None], terms=[dict(ix=0,iy=0,coefficient=str(A)),
                                          dict(ix=1,iy=0,coefficient=str(B))])
    validate_network(net)
    return DiffusionCase(INTERFACE,2,loads), net


def poly_value(p,x):
    return sum((v*x**i for i,v in enumerate(p)),F(0))


def deriv(p):
    return tuple(i*p[i] for i in range(1,len(p)))


def pair_integral(p,q,l,r):
    return sum((u*v*(r**(i+j+1)-l**(i+j+1))/(i+j+1)
                for i,u in enumerate(p) for j,v in enumerate(q)),F(0))


def exact_compliance():
    total = F(0)
    for l,r,k,p in ((F(0),INTERFACE,1,H_LEFT),(INTERFACE,F(1),2,H_RIGHT)):
        dp = deriv(p)
        total += k*(pair_integral(dp,dp,l,r)/30 + pair_integral(p,p,l,r)/3)
    return total


def tanh_bounds(x):
    """A positive Taylor series and geometric tail for exp(2x), 0<=x<=1."""
    assert 0 <= x <= 1
    z = 2*x
    total = term = F(1)
    degree = 32
    for i in range(1,degree+1):
        term *= z/i
        total += term
    peak = total + term*z/(degree+1)/(1-z/(degree+2))
    return (total-1)/(total+1), (peak-1)/(peak+1)


def times(c, lo, hi):
    bounds = c*lo, c*hi
    return min(bounds),max(bounds)


def square(lo,hi):
    return (F(0) if lo<=0<=hi else min(lo*lo,hi*hi)),max(lo*lo,hi*hi)


def point(x,k,p):
    # R = x(1-x)[A+B tanh(x)] - H(x), and the error is R(x)y(1-y).
    t,s = tanh_bounds(x)
    f0,f1 = A+B*t,A+B*s
    env = x*(1-x)
    h = poly_value(p,x)
    hprime = poly_value(deriv(p),x)
    r2 = square(env*f0-h,env*f1-h)
    lo,hi = times(1-2*x,f0,f1)
    rp2 = square(lo+env*B*(1-s*s)-hprime,hi+env*B*(1-t*t)-hprime)
    scale10 = 10**23
    # Fixed-denominator rounding keeps Simpson sums small with directed bounds.
    return (F(floor(k*(rp2[0]/30+r2[0]/3)*scale10),scale10),
            F(ceil(k*(rp2[1]/30+r2[1]/3)*scale10),scale10))


def derivative_bound(k,p,order):
    # P_{n+1}(t)=(1-t²)P'_n(t) for d^n tanh(x)/dx^n=P_n(tanh(x)).
    polysup, coeff = [], [F(0),F(1)]
    for n in range(order+2):
        polysup.append(sum(map(abs,coeff)))
        d = deriv(coeff)
        coeff = [F(0)]*(len(d)+2)
        for i,c in enumerate(d):
            coeff[i] += c
            coeff[i+2] -= c
    tanh_factor = [abs(A)+abs(B)] + [abs(B)*v for v in polysup[1:]]
    envelope = [F(1,4),F(1),F(2)]
    sup = []
    for n in range(order+2):
        hp = sum(abs(c)*F(factorial(i),factorial(i-n)) for i,c in enumerate(p) if i>=n)
        sup.append(hp+sum(comb(n,j)*envelope[j]*tanh_factor[n-j] for j in range(min(n,2)+1)))
    return k*sum(comb(order,i)*(sup[i+1]*sup[order+1-i]/30+sup[i]*sup[order-i]/3)
                 for i in range(order+1))


def independent_energy(panels=128, *, order=8):
    """Strict enclosure of the squared true error for manufactured() only.

    Order four uses Simpson subintervals; order eight uses seven positive
    Newton–Cotes weights per panel and an explicit Taylor remainder bound.
    """
    if not isinstance(panels,int) or panels<2 or panels%2:
        raise ValueError("Use a positive even number of panels per material")
    if order not in (4,8):
        raise ValueError("Use order 4 or 8")
    low = high = F(0)
    for l,r,k,p in ((F(0),INTERFACE,1,H_LEFT),(INTERFACE,F(1),2,H_RIGHT)):
        step = (r-l)/panels
        left = right = F(0)
        if order == 8:
            weights = (41,216,27,272,27,216,41)
            # Prove exactness on powers 0..7 directly. The weights sum to one.
            assert all(sum(F(w,840)*F(j,6)**d for j,w in enumerate(weights))==F(1,d+1)
                       for d in range(8))
            previous = point(l,k,p)
            for i in range(panels):
                for j,w in enumerate(weights):
                    val = previous if j==0 else point(l+(i+F(j,6))*step,k,p)
                    left += w*val[0]
                    right += w*val[1]
                previous = val
            # Both the integral and the positive quadrature average of the
            # pointwise Taylor remainder can deviate by M*(step/2)^8/8!.
            rem = 2*(r-l)*(step/2)**8*derivative_bound(k,p,8)/factorial(8)
            low += step*left/840-rem
            high += step*right/840+rem
            continue
        for i in range(panels+1):
            a,b = point(l+i*step,k,p)
            w = 1 if i in (0,panels) else (4 if i%2 else 2)
            left += w*a
            right += w*b
        rem = (r-l)*step**4*derivative_bound(k,p,4)/180
        low += step*left/3-rem
        high += step*right/3+rem
    return max(F(0),low),high


def main():
    from phase5_integral import energy_interval

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels",type=int,default=128)
    args = parser.parse_args()
    case, network = manufactured()
    assert poly_value(H_LEFT,INTERFACE)==poly_value(H_RIGHT,INTERFACE)
    assert poly_value(deriv(H_LEFT),INTERFACE)==2*poly_value(deriv(H_RIGHT),INTERFACE)!=0
    c = exact_compliance()
    for degree in (2,3,4):
        b = compliance_bounds(case.interface,case.kappa,case.loads,degree)
        assert b["lower"] == c <= b["upper"]
        if degree>=3:
            assert c==b["upper"]
    null = compliance_bounds(INTERFACE,2,(),degree=2)
    assert null["lower"] == null["upper"] == 0
    for a in (F(1,3),F(1,2)):
        loads = (Mode((1,),(0,),(1,)),Mode((0,),(1,),(0,2)))
        flipped = tuple(Mode(affine(p.right,1,-1),affine(p.left,1,-1),p.y) for p in loads)
        prior = None
        for degree in (2,3,4):
            b = compliance_bounds(a,3,loads,degree)
            reverse = compliance_bounds(1-a,F(1,3),flipped,degree)
            assert (reverse["lower"],reverse["upper"]) == (3*b["lower"],3*b["upper"])
            if prior is not None:
                assert prior["lower"] <= b["lower"] <= b["upper"] <= prior["upper"]
            prior = b
    bounds = compliance_bounds(case.interface,case.kappa,case.loads,3)
    neural = energy_interval(case,network,abs_tol=F(1,10**8))
    online_lo = neural["lower"]+bounds["lower"]
    online_hi = neural["upper"]+bounds["upper"]
    panels = args.panels
    lower,upper = independent_energy(panels)
    while not (online_lo<=lower<=upper<=online_hi) and panels < 1024:
        panels *= 2
        lower,upper = independent_energy(panels)
    assert 0 < online_lo <= lower < upper <= online_hi
    print(f"manufactured C={c}, Q3 primal and equilibrated bounds coincide")
    print(f"online squared enclosure [{float(online_lo):.17g}, {float(online_hi):.17g}], "
          f"{neural['panels']} neural integration panels")
    print(f"direct gradient error squared in [{float(lower):.13g}, {float(upper):.13g}]")
    print(f"direct panels per material={panels}, rigorous lower={lower}, upper={upper}")


if __name__ == "__main__":
    main()
