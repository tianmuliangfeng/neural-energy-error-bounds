"""Independent element integration, oscillation checks and historical FEM regression."""
from fractions import Fraction as F

from completion_fem import WitnessState, audit_field, basis, solve_fem
from completion_load import chebyshev, oscillation, projected_modes
from modal_core import at, multiply, primitive
from phase5_pde_check import exact_compliance, manufactured
from phase7_fem import solve_fem as historical_q1
from phase7_fem_check import ALPHA, RULE, exact_fields


def value(poly,x):
    return sum((q*x**j for j,q in enumerate(poly)),F(0))


def slope(poly,x):
    return sum((j*q*x**(j-1) for j,q in enumerate(poly) if j),F(0))


def independent_grad(fields,coeff,side,t,y,width):
    dx=dy=F(0)
    for m,c in zip(fields,coeff):
        xx=m.right if side else m.left
        dx+=c*slope(xx,t)*value(m.y,y)/width
        dy+=c*value(xx,t)*slope(m.y,y)
    return dx,dy


def manufactured_local(field):
    """Positive degree-seven exact rule using physical derivatives and a known exact field."""
    degrees=field["degrees"]
    bases=[basis(degrees,dual) for dual in (False,True)]
    coeff=[list(map(F,field[name])) for name in ("temperature","stream")]
    gaps=[]
    err=fluxerr=F(0)
    for side,(base,width) in enumerate(((F(0),ALPHA),(ALPHA,1-ALPHA))):
        local=F(0)
        for t,wx in RULE:
            for y,wy in RULE:
                x=base+width*t
                a,ux,uy,_,p=exact_fields(x,y,side)
                # exact_fields uses a left-origin lift; new FEM starts it at alpha.
                p-=exact_fields(ALPHA,y,False)[4]
                zx,zy=independent_grad(bases[0],coeff[0],side,t,y,width)
                sx,sy=independent_grad(bases[1],coeff[1],side,t,y,width)
                qx,qy=-p+sy,-sx
                w=wx*wy*width
                local+=w*((qx-a*zx)**2+(qy-a*zy)**2)/a
                err+=w*a*((zx-ux)**2+(zy-uy)**2)
                fluxerr+=w*((qx-a*ux)**2+(qy-a*uy)**2)/a
        gaps.append(local)
    return tuple(gaps),err,fluxerr


def independent_load_residual(alpha,kappa,n):
    """Bound int (f-f_n)^2/a by exactly integrating the squared residual numerator."""
    T=chebyshev(n+1)
    denom=at(T,-2)**2
    H=primitive(primitive(multiply(T,T)))
    xs=sorted({F(0),alpha/2,alpha,(1+alpha)/2,F(1)})
    ys=[F(j,4) for j in range(5)]
    lower=upper=F(0)
    modes=projected_modes(alpha,"reciprocal",n)
    for x0,x1 in zip(xs,xs[1:]):
        right=x0>=alpha
        a=kappa if right else 1
        for y0,y1 in zip(ys,ys[1:]):
            # H''(z)=T(z)^2. Two integrations in x,y give the corner difference.
            mass=(at(H,x1+y1-1)-at(H,x1+y0-1)-at(H,x0+y1-1)+at(H,x0+y0-1))/(a*denom)
            assert mass>0
            lower+=mass/(1+x1+y1)**2
            upper+=mass/(1+x0+y0)**2
            x,y=(x0+x1)/2,(y0+y1)/2
            t=(x-alpha)/(1-alpha) if right else x/alpha
            f_n=sum(value(m.right if right else m.left,t)*value(m.y,y) for m in modes)
            assert (1-(1+x+y)*f_n)*at(T,-2)==value(T,x+y-1)
    delta=oscillation(alpha,kappa,"reciprocal",n)
    assert 0<lower<=upper and upper/9<delta**2
    return dict(degree=n,weighted_source_residual_lower_sq=lower,weighted_source_residual_upper_sq=upper,
                independent_dual_bound_sq=upper/9,online_delta=delta)


def check():
    case,_=manufactured()
    witness=WitnessState(case.interface,case.kappa,case.loads,exact=True)
    rows=[]
    for _ in range(3):
        r=witness.current()
        gaps,err,fluxerr=manufactured_local(r["field"])
        assert gaps==r["local_gaps"] and sum(gaps)==err+fluxerr
        assert exact_compliance()==r["primal_score"]+err==r["dual_energy"]-fluxerr
        rows.append(dict(degrees=r["degrees"],primal_error_sq=err,flux_error_sq=fluxerr,local_gaps=gaps))
        witness.refine(max_degree=3)
    assert rows[-1]["primal_error_sq"]==rows[-1]["flux_error_sq"]==0
    fld=dict(r["field"])
    fld["temperature"]=fld["temperature"].copy()
    fld["temperature"][0]=str(F(fld["temperature"][0])+F(1,53))
    z=audit_field(case.interface,case.kappa,fld,case.loads)
    gaps,err,fluxerr=manufactured_local(fld)
    assert err>0 and gaps==z["local_gaps"] and z["upper_sq"]==err+fluxerr
    degrees=(0,2,6,10)
    data=[independent_load_residual(F(2,5),F(1,10),n) for n in degrees]
    assert all(data[i+1]["online_delta"]<data[i]["online_delta"] for i in range(len(data)-1))
    state={}
    first=solve_fem("2/5","1/10",F(3,200)**2,load="reciprocal",state=state)
    arrived=solve_fem("2/5","1/10",first["upper_sq"],load="reciprocal",state=state)
    coarse=solve_fem("2/5",2,F(1,10**12),max_degree=2)
    assert first["decision"]=="certified" and arrived["reused"] and arrived["upper_sq"]==first["upper_sq"]
    assert audit_field("2/5","1/10",first["field"],"reciprocal")["upper_sq"]==first["upper_sq"]
    assert coarse["decision"]=="budget_exhausted" and coarse["upper_sq"]>coarse["target_sq"]
    old=historical_q1("2/5",2,F(3,200)**2,return_field=True)
    assert old["U"]=="0.012661830148"
    return dict(nonzero_interface_flux=F(1,12),manufactured_levels=rows,perturbed_error_sq=err,
                source_residual_checks=data,reciprocal_field_sq=first["upper_sq"],
                exact_target_reused=arrived["reused"],budget_decision=coarse["decision"],
                historical_q1_U=old["U"])


if __name__=="__main__":
    import json
    print(json.dumps(check(),default=str,indent=2))
