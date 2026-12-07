"""Verify shifted-interface FEM assembly, the equilibrated flux and the returned field."""

from fractions import Fraction as F
from math import isclose

from adaptive_fem_2d import Grid, assemble, audit, run, small_mesh_check
from phase5_pde_check import exact_compliance, manufactured
from phase7_fem import PolynomialLoad, audit_field, solve_fem


ALPHA = F(1,3)
RULE = tuple((F(i,6),F(w,840)) for i,w in enumerate((41,216,27,272,27,216,41)))


def exact_fields(x,y,right):
    """Manufacture in physical coordinates, independently of local Mode transforms."""
    Y = y*(1-y)
    if right:
        H = F(1,12)+2*x/3-3*x*x/4
        Hp = F(2,3)-3*x/2
        k = 2
        load = 3*Y+4*H
        def prim(t):
            return t/12+t*t/3-t**3/4
        primitive = (2*Y*ALPHA+ALPHA**2-2*ALPHA**3/3+
                     3*Y*(x-ALPHA)+4*(prim(x)-prim(ALPHA)))
    else:
        H = x*(1-x)
        Hp = 1-2*x
        k = 1
        load = 2*Y+2*H
        primitive = 2*Y*x+x*x-2*x**3/3
    return k,Hp*Y,H*(1-2*y),load,primitive


def samples(grid):
    for _,_,ids,x0,x1,y0,y1 in grid.cells():
        hx,hy=x1-x0,y1-y0
        right=x0>=grid.interface
        for s,wx in RULE:
            for t,wy in RULE:
                ph = ((1-s)*(1-t),s*(1-t),(1-s)*t,s*t)
                gx = (-(1-t)/hx,(1-t)/hx,-t/hx,t/hx)
                gy = (-(1-s)/hy,-s/hy,(1-s)/hy,s/hy)
                yield ids,wx*wy*hx*hy,ph,gx,gy,exact_fields(x0+s*hx,y0+t*hy,right)


def check_assembly(grid,modes):
    for dual in (False,True):
        free,rows,loads = assemble(grid,F(2),PolynomialLoad(ALPHA,modes),dual)
        idx = {node:i for i,node in enumerate(free)}
        n=len(free)
        rhs = [F(0)]*n
        matrix = [[F(0)]*n for _ in range(n)]
        for ids,w,phi,gx,gy,(a,ux,uy,f,p) in samples(grid):
            for i,node in enumerate(ids):
                if node not in idx:
                    continue
                k=idx[node]
                rhs[k] += w*(p*gy[i]/a if dual else a*(ux*gx[i]+uy*gy[i]))
                for j,neighbor in enumerate(ids):
                    if neighbor in idx:
                        norm = gx[i]*gx[j]+gy[i]*gy[j]
                        matrix[k][idx[neighbor]] += w*(norm/a if dual else a*norm)
        assert all(isclose(float(q),z,abs_tol=1e-13,rel_tol=1e-13) for q,z in zip(rhs,loads))
        assert all(isclose(float(q),row.get(j,0),abs_tol=1e-13,rel_tol=1e-13)
                   for ref,row in zip(matrix,rows) for j,q in enumerate(ref))


def direct_error(grid,v,psi):
    """Direct quadrature of the true continuous error and independent flux defect."""
    primal_error = flux_error = discrepancy = F(0)
    for ids,w,phi,gx,gy,(a,ux,uy,f,p) in samples(grid):
        vx,vy = (sum((v[node]*z for node,z in zip(ids,d)),F(0)) for d in (gx,gy))
        sx = -p+sum((psi[node]*z for node,z in zip(ids,gy)),F(0))
        sy = -sum((psi[node]*z for node,z in zip(ids,gx)),F(0))
        primal_error += w*a*((vx-ux)**2+(vy-uy)**2)
        flux_error += w*((sx-a*ux)**2+(sy-a*uy)**2)/a
        discrepancy += w*((sx-a*vx)**2+(sy-a*vy)**2)/a
    return primal_error,flux_error,discrepancy


def fast_moments_check():
    # This includes the shifted-interface x-primitive of the piecewise-linear
    # forcing and compares the optimized named-load path to the general moments.
    grid=Grid((F(0),F(1,7),ALPHA,F(2,3),F(1)),(F(0),F(2,5),F(1)),ALPHA)
    from select_modes_2d import load_family
    v=[F(0)]*15
    for i in grid.free_nodes(False):
        v[i]=F(i-5,17)
    psi=[F(i*i%13,11) for i in range(15)]
    for name in ("constant","split_y","linear_y"):
        poly=PolynomialLoad(ALPHA,load_family(name))
        for dual in (False,True):
            a,rows,old=assemble(grid,2,name,dual)
            b,rows2,new=assemble(grid,2,poly,dual)
            assert a==b and rows==rows2
            assert all(isclose(x,y,abs_tol=1e-14) for x,y in zip(old,new))
        assert audit(grid,F(2),name,v,psi)==audit(grid,F(2),poly,v,psi)


def check():
    assert all(sum(w*t**d for t,w in RULE)==F(1,d+1) for d in range(8))
    for y in (F(1,3),F(2,3)):
        a,gx,_,_,lift=exact_fields(ALPHA,y,False)
        b,hx,_,_,right_lift=exact_fields(ALPHA,y,True)
        assert a*gx==b*hx!=0 and lift==right_lift
    case,_=manufactured()
    initial=Grid((F(0),ALPHA,F(1)),(F(0),F(1,2),F(1)),ALPHA)
    check_assembly(initial,case.loads)
    fast_moments_check()
    goal=F(1,20)**2
    result=solve_fem(ALPHA,2,goal,load=case.loads,return_field=True)
    assert result["decision"]=="certified" and result["levels"]>1
    field=result["field"]
    assert audit_field(ALPHA,2,field,case.loads)==(result["eta_sq"],result["primal_score"],result["dual_energy"])
    grid=Grid(field["xs"],field["ys"],ALPHA)
    e2,flux2,gap=direct_error(grid,field["temperature"],field["stream"])
    assert 0<e2<gap==result["upper_sq"]<=goal
    assert e2+flux2==gap
    assert result["primal_score"]+e2==exact_compliance()==result["dual_energy"]-flux2
    small_mesh_check()
    # Preserve the original centered algorithm and quantify its actual return.
    centered=solve_fem("1/2",2,F(3,200)**2)
    assert centered["upper_sq"]==run(2,F(3,200))[-1]["eta_sq"]
    offcenter=solve_fem("2/5",2,F(3,200)**2)
    assert offcenter["decision"]=="certified" and offcenter["upper_sq"]<=F(3,200)**2
    limited=solve_fem("2/5",2,F(1,10**18),max_cells=4)
    assert limited["decision"]=="budget_exhausted" and limited["levels"]==1
    exact_stop=solve_fem("2/5",2,limited["eta_sq"],max_steps=1)
    assert exact_stop["decision"]=="certified" and exact_stop["eta_sq"]==limited["eta_sq"]
    return dict(manufactured_error_sq=e2,manufactured_flux_error_sq=flux2,
                manufactured_eta_sq=gap,manufactured_cells=result["cells"],
                centered_U=centered["U"],offcenter_U=offcenter["U"])


if __name__=="__main__":
    for k,v in check().items():
        print(f"{k}={v}")
