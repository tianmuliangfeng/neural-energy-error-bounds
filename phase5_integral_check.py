"""Manufactured polynomial, exact symmetries and a concentrated layer; no reference solver."""

from fractions import Fraction as F
from types import SimpleNamespace

from modal_core import ONE, Mode, affine, derivative, moment, scale
from phase5_integral import energy_interval, tanh_bounds


def model(x, y, terms):
    return dict(architecture="separable_tanh",x_features=x,y_features=y,
                terms=[dict(ix=i,iy=j,coefficient=c) for i,j,c in terms])


def problem(beta, kappa, loads):
    return SimpleNamespace(interface=F(beta),kappa=F(kappa),loads=loads)


def series_tanh(x):
    """Independent rational alternating enclosure for exp(-2x), 0 <= x <= 1."""
    total = term = F(1)
    for n in range(1, 65):
        term *= -2*x/n
        total += term
    exp_hi = total
    exp_lo = total + term*(-2*x)/65
    return (1-exp_hi)/(1+exp_hi), (1-exp_lo)/(1+exp_lo)


def polynomial_case():
    bubble = (F(0),F(1),F(-1))
    slope = derivative(bubble)
    source = Mode((1,2,3),(2,-1),(2,0,1))
    p = problem(F(2,5),F(7,3),(source,))
    net = model([None],[None],[(0,0,F(3,2))])
    truth = F(0)
    for name,l,r,k in (("left",0,p.interface,1),("right",p.interface,1,p.kappa)):
        length = r-l
        b, bp = affine(bubble,l,length), affine(slope,l,length)
        truth += F(9,4)*k*length*(moment(bp,bp)*moment(bubble,bubble)
                                 +moment(b,b)*moment(slope,slope))
        truth -= 3*length*moment(getattr(source,name),b)*moment(source.y,bubble)
    out = energy_interval(p,net,abs_tol=F(1,10**15))
    assert out["lower"] <= truth <= out["upper"] and out["converged"]


def reflected_case():
    p = problem(F(2,5),3,(Mode(ONE,ONE,ONE),))
    q = problem(1-p.interface,1/p.kappa,(Mode(ONE,ONE,scale(ONE,1/p.kappa)),))
    y = [None,dict(weight=-4,bias=F(1,2))]
    terms = [(0,0,F(-1,4)),(1,0,F(1,3)),(1,1,F(1,5))]
    a = model([None,dict(weight=3,bias=-1,abs_weight=7)],y,terms)
    b = model([None,dict(weight=-3,bias=2,abs_weight=7)],y,terms)
    m = energy_interval(p,a)
    n = energy_interval(q,b)
    assert m["converged"] and n["converged"]
    assert max(m["lower"],3*n["lower"]) <= min(m["upper"],3*n["upper"])


def narrow_case():
    steepness, center = 1024, F(89,256)
    net = model([dict(weight=steepness,bias=-steepness*center)],[None],[(0,0,1)])
    p = problem(F(1,2),1,())
    fine = energy_interval(p,net,abs_tol=F(1,10**6))
    coarse = energy_interval(p,net,max_panels=3,abs_tol=F(1,10**10))
    # Across [c-1/w,c+1/w], Cauchy-Schwarz bounds the x-gradient energy
    # below via the endpoint values. The y bubble has squared norm 1/30.
    t = series_tanh(F(1))[0]
    assert t > F(3,4)
    endpoints = (center-F(1,steepness),center+F(1,steepness))
    floor = F(steepness,60)*(t*sum(x*(1-x) for x in endpoints))**2
    assert fine["lower"] > floor > 1 and fine["converged"]
    assert coarse["lower"] <= fine["lower"] <= fine["upper"] <= coarse["upper"]
    assert not coarse["converged"]
    print("Narrow layer:",fine["panels"],"panels; independent energy floor",float(floor))


def main():
    for value in (F(0),F(1,37),F(1),F(11),F(10000)):
        lo,hi = tanh_bounds(value)
        assert -1 <= lo <= hi <= 1 and hi-lo <= F(2,2**80)
        assert tanh_bounds(-value) == (-hi,-lo)
        a,b = tanh_bounds(2*value)
        assert 2*lo/(1+lo*lo) <= b and a <= 2*hi/(1+hi*hi)
        if 0 < value <= 1:
            exact_lo, exact_hi = series_tanh(value)
            assert lo <= exact_lo <= exact_hi <= hi
    polynomial_case()
    reflected_case()
    narrow_case()
    print("Passed exact polynomial, mirrored kink, narrow layer, point tests and capped integration.")


if __name__ == "__main__":
    main()
