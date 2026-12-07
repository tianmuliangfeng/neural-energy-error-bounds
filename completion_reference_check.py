"""Post-decision reference regression on historical geometries only."""
from fractions import Fraction as F
from math import ceil, factorial, floor

from completion_load import reciprocal_polynomial
from completion_reference import cheb_projection, polynomial_compliance
from phase7_reference import constant_compliance
from reference_2d import pi_bounds


def other_pi():
    """pi/4=atan(1/2)+atan(1/3), two alternating brackets at each point."""
    bounds=[]
    for denominator in (2,3):
        x=F(1,denominator)
        low=sum(((-1)**j*x**(2*j+1)/(2*j+1) for j in range(84)),F(0))
        bounds.append((low,low+x**169/169))
    return tuple(4*sum(pair[i] for pair in bounds) for i in (0,1))


def homogeneous_double_sine(p,sup,dsup,cutoff=48):
    """Full square eigenfunctions. Integrate the polynomial load at its four corners."""
    # Only even derivatives enter sine integrals after integration by parts.
    pi0,pi1=other_pi()
    unit=10**34
    qmax=(len(p)-1)//2
    corners=[]
    for j in range(qmax+1):
        d=2*j
        v=[p[i]*F(factorial(i),factorial(i-d)) for i in range(d,len(p))]
        corners.append([sum((c*t**i for i,c in enumerate(v)),F(0)) for t in (-1,0,1)])
    powers=[(F(floor(unit/pi1**(2*j+2)),unit),
             F(ceil(unit/pi0**(2*j+2)),unit)) for j in range(qmax+1)]
    lo=hi=0
    even_mode=False
    for m in range(1,cutoff+1):
        for n in range(1,cutoff+1):
            sm,sn=(-1)**m,(-1)**n
            low=high=F(0)
            for j,(c0,c1,c2) in enumerate(corners):
                trace=c0-(sm+sn)*c1+sm*sn*c2
                if not trace:
                    continue
                coeff=(-1)**j*trace*sum((F(1,m**(2*r+1)*n**(2*(j-r)+1))
                                          for r in range(j+1)),F(0))
                u,v=sorted(q*coeff for q in powers[j])
                low+=u
                high+=v
            smallest=0 if low<=0<=high else min(low**2,high**2)
            if ((m%2==0) or (n%2==0)) and smallest:
                even_mode=True
            denominator=m*m+n*n
            lo+=floor(4*smallest*powers[0][0]*unit/denominator)
            hi+=ceil(4*max(low**2,high**2)*powers[0][1]*unit/denominator)
    # Omitted modes form a subset of two transverse tails. Symmetry in x,y.
    tail=4*(2*sup+dsup)**2/(3*pi0**4*cutoff**3)
    return F(lo,unit),F(hi,unit)+tail,even_mode


def overlap(a,b):
    if max(a[0],b[0])>min(a[1],b[1]):
        raise ArithmeticError("Independent reference intervals do not overlap")


def check():
    p0,p1=pi_bounds()
    pi0,pi1=other_pi()
    assert p0<=pi0<pi1<=p1
    a,k=F(2,5),F(2)
    # Compare the general solver on constant p to a differently integrated formula.
    const=polynomial_compliance(a,k,(F(1),),192,F(1),F(0))
    specialized=constant_compliance(a,k,1024)
    assert const[0]<=specialized[0]<specialized[1]<=const[1]
    poly,T=cheb_projection(6)
    assert poly==reciprocal_polynomial(6)
    sup=1+F(1,T)
    dsup=sup+F(49,T)
    rows=[]
    for p,s,d in [((F(0),F(1)),F(1),F(1)),(poly,sup,dsup)]:
        full=homogeneous_double_sine(p,s,d)
        mode=polynomial_compliance(a,F(1),p,192,s,d)
        assert full[0]<=mode[0]<=mode[1]<=full[1]
        assert full[2]
        rows.append(dict(degree=len(p)-1,homogeneous_double_sine_lower=full[0],
                         homogeneous_double_sine_upper=full[1],nonzero_even_mode=full[2],
                         matching_formula_lower=mode[0],matching_formula_upper=mode[1]))
    mode=polynomial_compliance(a,k,poly,192,sup,dsup)
    fine=polynomial_compliance(a,k,poly,384,sup,dsup)
    assert mode[0]<=fine[0]<fine[1]<=mode[1]
    reflected=polynomial_compliance(1-a,1/k,tuple(c*(-1)**i for i,c in enumerate(poly)),384,sup,dsup)
    overlap(fine,(reflected[0]/k,reflected[1]/k))
    return dict(development_alpha=str(a),development_kappa=str(k),constant_reference=specialized,
                homogeneous_checks=rows,reciprocal_projection=fine,reflected=reflected)


if __name__=="__main__":
    import json
    print(json.dumps(check(),default=str,indent=2))
