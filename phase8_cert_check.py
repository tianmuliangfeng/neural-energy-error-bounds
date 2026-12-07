"""Independent physical-coordinate verification of the transformed energy and strip kernel."""

from fractions import Fraction as F
import json
from math import comb, factorial
from pathlib import Path

from modal_core import affine, scale
from phase5_data import case_from_data
from phase5_pde_check import (A,B,H_LEFT,H_RIGHT,INTERFACE,deriv,exact_compliance,manufactured,
                              pair_integral,poly_value,square,tanh_bounds,times)
from phase6_manufactured import nested_derivative_bounds,round_interval
from phase8_cert import certify_file,strip_integral


FIXTURE = Path(__file__).resolve().parent/"phase8"/"development"/"manufactured.json"
GRID = 10**27
SIDES = ((F(0),INTERFACE,F(1),F(0),F(3,2),H_LEFT),
         (INTERFACE,F(1),F(2),F(1,4),F(3,4),H_RIGHT))


def residual_node(x,side):
    _,_,a,intercept,slope,H = side
    s = intercept+slope*x
    tl,tu = round_interval(*tanh_bounds(s),GRID)
    tl,tu = max(F(0),tl),min(F(1),tu)
    sl,su = round_interval(tanh_bounds(tl)[0],tanh_bounds(tu)[1],GRID)
    sl,su = max(F(0),sl),min(F(1),su)
    # h_v(x) = s(1-s) [A+B tanh(tanh(s))]. Bounds use rational arithmetic.
    ql,qu = A+B*sl,A+B*su
    l1,u1 = (1-tu**2)*(1-su**2),(1-tl**2)*(1-sl**2)
    bubble = s*(1-s)
    rlo,rhi = times(1-2*s,ql,qu)
    dvl,dvu = slope*(rlo+bubble*B*l1),slope*(rhi+bubble*B*u1)
    h,hp = poly_value(H,x),poly_value(deriv(H),x)
    r2 = square(bubble*ql-h,bubble*qu-h)
    dr2 = square(dvl-hp,dvu-hp)
    dens = round_interval(a*(dr2[0]/30+r2[0]/3),a*(dr2[1]/30+r2[1]/3),GRID)
    # For the interface check, use y=1/2; temperature has a factor B(1/2)=1/4.
    return dens,(a*dvl/4,a*dvu/4)


def density_derivative(side,order):
    _,_,a,_,slope,H = side
    nested = nested_derivative_bounds(order+1)
    q = [abs(A)+abs(B)] + [abs(B)*v for v in nested[1:]]
    bubble = (F(1,4),F(1),F(2))
    sup = []
    for n in range(order+2):
        exact = sum(abs(c)*F(factorial(i),factorial(i-n)) for i,c in enumerate(H) if i>=n)
        learned = sum(comb(n,j)*bubble[j]*q[n-j] for j in range(min(n,2)+1))
        sup.append(exact+slope**n*learned)
    return a*sum(comb(order,j)*(sup[j+1]*sup[order-j+1]/30+sup[j]*sup[order-j]/3)
                 for j in range(order+1))


def direct_error(panels=64):
    weights = (41,216,27,272,27,216,41)
    assert all(sum(F(w,840)*F(j,6)**k for j,w in enumerate(weights))==F(1,k+1)
               for k in range(8))
    low,high = F(0),F(0)
    for side in SIDES:
        left,right = side[:2]
        h = (right-left)/panels
        nodes = [residual_node(left+i*h/6,side)[0] for i in range(6*panels+1)]
        for i in range(panels):
            for j,w in enumerate(weights):
                nl,nu = nodes[6*i+j]
                low += h*w*nl/840
                high += h*w*nu/840
        rem = 2*(right-left)*(h/2)**8*density_derivative(side,8)/factorial(8)
        low -= rem
        high += rem
    return low,high


def exact_strip(left,right):
    """F for the same manufactured load and a constant output N=b3, in physical x.

    f=-a(H'' B(y)-2H). Integrating the vertical factors exactly gives the terms below.
    """
    total = F(0)
    for xmin,xmax,a,intercept,slope,H in SIDES:
        l,r = max(xmin,left),min(xmax,right)
        if l>=r:
            continue
        v = scale(affine((0,1,-1),intercept,slope),A)
        dv,ddH = deriv(v),deriv(deriv(H))
        gradient = pair_integral(dv,dv,l,r)/30+pair_integral(v,v,l,r)/3
        forcing = pair_integral(scale(ddH,-1),v,l,r)/30+pair_integral(H,v,l,r)/3
        total += a*(gradient-2*forcing)
    return total


def check():
    if not __debug__:
        raise RuntimeError("Use the default Python mode with assertions enabled")
    data = json.loads(FIXTURE.read_bytes())
    case = case_from_data(data)
    assert case==manufactured()[0]
    cert = certify_file(FIXTURE,degree=3,f_width=F(1,10**9))
    assert cert["coordinate"]=="resistance" and cert["C_lower"]==cert["C_upper"]==exact_compliance()
    assert cert["F_width"]==2*cert["truncation_radius"]+cert["quadrature_width"]
    # This check follows the online decision, and uses no neural cubature or compliance.
    dl,du = direct_error()
    assert cert["lower_sq"]<=dl<=du<=cert["upper_sq"]
    assert cert["decision"]=="above_tolerance" and dl>F(3,200)**2
    true_flux = poly_value(deriv(H_LEFT),INTERFACE)/4
    assert true_flux==2*poly_value(deriv(H_RIGHT),INTERFACE)/4!=0
    flux = residual_node(INTERFACE,SIDES[0])[1]
    assert flux==residual_node(INTERFACE,SIDES[1])[1] and flux[0]>0
    coarse = certify_file(FIXTURE,degree=3,max_panels=2,f_width=F(1,10**15))
    assert coarse["stop_reason"]=="panel_budget" and not coarse["f_target_met"]
    assert coarse["lower_sq"]<=dl<=du<=coarse["upper_sq"]
    # Non-aligned and single-material subregions test the separate audit entry point.
    constant = dict(data,w3=["0"]*4)
    strips = []
    for x0,x1 in ((F(0),F(1,4)),(F(1,4),F(1,2)),(F(1,2),F(1))):
        sub = strip_integral(case,constant,"resistance",x0,x1,f_width=F(1,10**12))
        real = exact_strip(x0,x1)
        assert sub["lower"]<=real<=sub["upper"]
        strips.append({"xlo":str(x0),"xhi":str(x1),"exact_F":str(real),"width":str(sub["width"])})
    return dict(weights_sha256=cert["weights_sha256"],interface=str(INTERFACE),kappa="2",
                true_interface_flux_at_midheight=str(true_flux),
                prediction_flux_lower=str(flux[0]),prediction_flux_upper=str(flux[1]),
                method="physical gradients, analytic vertical integrals and degree-seven positive quadrature",
                direct_panels_per_material=64,direct_error_sq_lower=str(dl),direct_error_sq_upper=str(du),
                direct_width=str(du-dl),D=cert["D"],U=cert["U"],lower_sq=str(cert["lower_sq"]),
                upper_sq=str(cert["upper_sq"]),C_lower=str(cert["C_lower"]),C_upper=str(cert["C_upper"]),
                F_lower=str(cert["F_lower"]),F_upper=str(cert["F_upper"]),nodes=cert["nodes"],
                panels=cert["panels"],decision=cert["decision"],coarse_reason=coarse["stop_reason"],
                coarse_lower_sq=str(coarse["lower_sq"]),coarse_upper_sq=str(coarse["upper_sq"]),
                strip_checks=strips)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
