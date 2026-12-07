"""Manufactured exact tests for the residual lift and compact flux correction.

The comparison path uses bivariate power coefficients, exact rectangle
moments and physical derivatives. It does not call the solver's integration,
spectral-restriction, curl-direction or reference-solution routines.
"""

from fractions import Fraction as F
from math import comb

import phase4_residual as solver
from modal_core import Problem, primal_mode
from phase3_dual_check import manufactured
from phase4_core import bounds, prepare


HALF, H = F(1,2), F(1,4)


def legendre(n):
    return tuple(F((-1)**(n-i)*comb(n,i)*comb(n+i,i)) for i in range(n+1))


def tensor(x,y):
    return {(i,j): a*b for i,a in enumerate(x) for j,b in enumerate(y) if a*b}


def plus(p, q, coefficient=1):
    out = dict(p)
    for ij, val in q.items():
        out[ij] = out.get(ij,0) + coefficient*val
    return {ij:v for ij,v in out.items() if v}


def dx(p, axis, width):
    return {(i-1,j) if axis==0 else (i,j-1): v*(i if axis==0 else j)/width
            for (i,j),v in p.items() if (i if axis==0 else j)}


def product(p,q):
    return sum((v*w/F((i+k+1)*(j+l+1)) for (i,j),v in p.items() for (k,l),w in q.items()),F(0))


def trace(p, at):
    out = {}
    for (i,j),v in p.items():
        out = plus(out,{(0,j):v*at**i})
    return out


def restrict(p,side):
    # Cell t = (1+r)/2 left and r/2 right, r increases with physical x.
    offset = 0 if side else HALF
    out = {}
    for (i,j),v in p.items():
        out = plus(out,{(k,j):v*comb(i,k)*offset**(i-k)*HALF**k for k in range(i+1)})
    return out


def power(field):
    out = {}
    for (i,j),v in field.items():
        out = plus(out,tensor(legendre(i),legendre(j)),v)
    return out


def direct_gap(fields, k, width):
    return sum(width*sum(product(p,p) for p in pair)/(k if side else 1)
               for side,pair in enumerate(fields))


def primitive(n):
    return (F(0),) + tuple(c/F(i+1) for i,c in enumerate(legendre(n)))


def check_strip_step(cells, modal, raw, k, degree):
    fields = [tuple(power(p) for p in pair) for pair in modal]
    assert direct_gap(fields,k,HALF)==raw
    strips = [tuple(restrict(p,side) for p in pair) for side,pair in enumerate(fields)]
    inside = direct_gap(strips,k,H)
    best, choice = F(0), None
    for side, pair in enumerate(strips):
        weight = H/(k if side else 1)
        for i in range(1,degree+1):
            for j in range(degree+1):
                y = list(primitive(j))
                y[0] -= sum(c/F(l+1) for l,c in enumerate(y))
                stream = tensor(primitive(i),y)
                vx, vy = dx(stream,1,1), plus({},dx(stream,0,H),-1)
                assert not trace(vx,0) and not trace(vx,1)
                assert not plus(dx(vx,0,H),dx(vy,1,1))
                norm = product(vx,vx)+product(vy,vy)
                dot = product(pair[0],vx)+product(pair[1],vy)
                gain = weight*dot*dot/norm
                if gain > best:
                    best, choice = gain, (side,vx,vy,dot/norm)
    result, count = solver.relax_flux(cells,modal,raw,F(0),degree=degree,max_modes=1,strip=True)
    assert count == 1 and best > 0 and choice
    side, vx, vy, coef = choice
    strips[side] = (plus(strips[side][0],vx,-coef),plus(strips[side][1],vy,-coef))
    actual = raw-inside + direct_gap(strips,k,H)
    assert result == raw-best == actual
    return result


def mode_power(field, side):
    out = {}
    for mode,val in field.items():
        out = plus(out,tensor(mode.right if side else mode.left,mode.y),val)
    return out


def main():
    zero = Problem(10,())
    cells, jump, value = solver.split_fields(zero,{})
    lifted, gap = solver.local_lift(cells,jump)
    assert value==gap==solver.witness(cells,jump)["squared"]==0
    assert solver.relax_flux(cells,lifted,gap,0,strip=True)==(0,0)
    for k in (F(1,10),F(10)):
        problem, exact, _, _, _ = manufactured(k)
        assert bounds(problem,exact,prepare(3))["status"]=="unsupported"
        exact_cells, exact_jump, exact_value = solver.split_fields(problem,exact)
        assert solver.local_lift(exact_cells,exact_jump)[1]==0 and not exact_jump
        v = dict(exact)
        v[primal_mode("left",1,2)] = F(3,7)
        v[primal_mode("hat",0,1)] = F(-1,5)
        cells, jump, value = solver.split_fields(problem,v)
        error = value-exact_value
        assert value==problem.primal_value(v) and error>0
        modal, raw = solver.local_lift(cells,jump)
        normals = []
        true_error = F(0)
        for side, pair in enumerate(modal):
            a = k if side else F(1)
            trial = mode_power(v,side)
            forcing = mode_power({m:F(1) for m in problem.loads},side)
            vx, vy = dx(trial,0,HALF), dx(trial,1,1)
            difference = plus(trial,mode_power(exact,side),-1)
            ex, ey = dx(difference,0,HALF), dx(difference,1,1)
            true_error += HALF*a*(product(ex,ex)+product(ey,ey))
            sigx, sigy = plus(power(pair[0]),vx,a), plus(power(pair[1]),vy,a)
            assert not plus(plus(dx(sigx,0,HALF),dx(sigy,1,1)),forcing)
            normals.append(trace(sigx,0 if side else 1))
        assert normals[0]==normals[1]
        assert true_error == error
        low = solver.witness(cells,jump,degree=3)["squared"]
        assert 0 < low <= error <= raw
        updated, count = solver.relax_flux(cells,modal,raw,0,degree=3,max_modes=2)
        assert count == 2 and error <= updated < raw
        tightened = check_strip_step(cells,modal,updated,k,3)
        assert error <= tightened < updated
    print("Verified zero field and two unsupported-load manufactured non-Ritz trials.")
    print("Verified divergence, interface and strip-edge normals and exact post-curl physical gaps.")


if __name__ == "__main__":
    main()
