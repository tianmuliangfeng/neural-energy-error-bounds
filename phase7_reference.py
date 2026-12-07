"""Independent, post-decision compliance for a constant load and a vertical interface.

Integrate each Fourier sine mode analytically on the two material segments.
All inputs and returned endpoints are exact rationals. The infinite tail is
bounded by transverse coercivity. No mesh, neural integration or flux is used.
"""

from fractions import Fraction as F

from phase5_data import ratio
from reference_2d import SCALE, ceil_scaled, exp_minus_bounds, floor_scaled, outward, pi_bounds


def _exp_step(length):
    p0,p1 = pi_bounds()
    # 0 < pi*length/2 < 2 so the alternating-series bracket applies.
    bottom = exp_minus_bounds(p1*length/2)[0]
    top = exp_minus_bounds(p0*length/2)[1]
    return outward(bottom**2,top**2)


def _segment(q, length, z0, z1):
    """Bounds for tanh(kL/2), tanh(kL), and L-2*tanh(kL/2)/k."""
    q0,q1 = q
    half0,half1 = (1-q1)/(1+q1),(1-q0)/(1+q0)
    full0,full1 = (1-q1*q1)/(1+q1*q1),(1-q0*q0)/(1+q0*q0)
    integral0 = max(F(0),length-2*half1*z1)
    integral1 = length-2*half0*z0
    return half0,half1,full0,full1,integral0,integral1


def _joint(a,b,kappa):
    """1/(coth(kL_left)+kappa*coth(kL_right)), monotone in both tangents."""
    return a*b/(b+kappa*a) if a and b else F(0)


def constant_compliance(interface,kappa,terms=2048):
    """Rigorous [C-,C+] for f=1, with a_left=1 and a_right=kappa.

    terms counts Fourier indices, including the zero even modes. All six
    protocol cases use the same cutoff; changing it affects only the audit.
    """
    left,kappa = ratio(interface),ratio(kappa)
    if not 0<left<1 or kappa<=0 or type(terms) is not int or terms<1:
        raise ValueError("An interior interface, positive conductivity and positive Fourier cutoff are required")
    right = 1-left
    p0,p1 = pi_bounds()
    steps = [_exp_step(length) for length in (left,right)]
    powers = [(F(1),F(1)),(F(1),F(1))]
    bottom = top = 0
    for n in range(1,terms+1):
        powers = [outward(lo*r0,hi*r1) for (lo,hi),(r0,r1) in zip(powers,steps)]
        if n%2==0:
            continue
        z0,z1 = 1/(n*p1),1/(n*p0)
        tl0,tl1,bl0,bl1,il0,il1 = _segment(powers[0],left,z0,z1)
        tr0,tr1,br0,br1,ir0,ir1 = _segment(powers[1],right,z0,z1)
        # (4/k)^2/(2*k^2) = 8/k^4, from the sine source coefficient.
        lterm = 8*z0**4*(il0+ir0/kappa+z0*(tl0+tr0)**2*_joint(bl0,br0,kappa))
        uterm = 8*z1**4*(il1+ir1/kappa+z1*(tl1+tr1)**2*_joint(bl1,br1,kappa))
        bottom += floor_scaled(lterm,SCALE)
        top += ceil_scaled(uterm,SCALE)
    tail = 8*(left+right/kappa)/(3*p0**4*terms**3)
    return outward(F(bottom,SCALE),F(top,SCALE)+tail)


def development_checks():
    """Development geometry/material checks, independent of all six test predictions."""
    from phase4_core import prepare
    from phase5_pde import compliance_bounds
    from reference_2d import energy_bounds

    for alpha in (F(1,2),F(2,5)):
        lo,hi = constant_compliance(alpha,2)
        coarse = constant_compliance(alpha,2,512)
        fem = compliance_bounds(alpha,2,"constant",degree=6)
        assert coarse[0]<=lo<hi<=coarse[1]
        assert fem["lower"]<=lo<hi<=fem["upper"]
        cells = ((alpha,1),(1-alpha,2))
        bubble_lower = sum(5*length**3/(72*a*(1+length**2)) for length,a in cells)
        lift_upper = sum(length**3/(3*a) for length,a in cells)
        geometry_factor = F(24,5)*(1+max(length**2 for length,_ in cells))
        assert bubble_lower<=fem["lower"] and fem["upper"]<=lift_upper<=geometry_factor*bubble_lower
        if alpha==F(1,2):
            old = energy_bounds(2,terms=4096)
            assert lo<=old[0]<=old[1]<=hi
    blocks = prepare(6)
    for neumann in (True,False):
        block = blocks.block(neumann,0)
        assert block.lower>0 and block.upper-block.lower<F(139,10**6)*block.lower


if __name__=="__main__":
    development_checks()
    print("Verified off-center and centered compliance formulas and contrast-independent mirror bounds.")
