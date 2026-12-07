"""Certified material-fitted two-element p-adaptive FEM, local gaps and reusable fields."""

from fractions import Fraction as F
from math import isfinite
from time import perf_counter

from completion_load import oscillation, projected_modes, sqrt_upper
from modal_core import (Mode, ONE, ZERO, at, bubble, clear_geometry_caches, derivative,
                        moment, plus, primitive, scale)
from phase5_certify import root_text


LINEAR = (F(0),F(1))
REVERSE = (F(1),F(-1))


def basis(degrees, dual):
    """Tensor bubbles, exterior vertices and shared traces. A stream gauge fixes (0,0)."""
    result = []
    common = min(degrees)
    yb = lambda n: [bubble(i) for i in range(1,n)]
    def add(left, right, ys):
        result.extend(Mode(left,right,y) for y in ys)
    shared = yb(common)
    add(LINEAR,REVERSE,([REVERSE,LINEAR]+shared) if dual else shared)
    for side,p in enumerate(degrees):
        ys = ([REVERSE,LINEAR] if dual else [])+yb(p)
        if dual:
            if side:
                add(ZERO,LINEAR,ys)
            else:
                add(REVERSE,ZERO,ys[1:])
        for i in range(1,p):
            if side:
                add(ZERO,bubble(i),ys)
            else:
                add(bubble(i),ZERO,ys)
    return tuple(result)


class BasisGeometry:
    """Integrate the two symmetric Gram blocks. Store their nonzero lower triangles."""
    def __init__(self, alpha, kappa, degrees, dual):
        self.modes = basis(degrees,dual)
        self.local = []
        self.gram = {}
        for side,(width,a) in enumerate(((alpha,F(1)),(1-alpha,kappa))):
            weight = 1/a if dual else a
            entries = []
            functions = [(i,m.right if side else m.left,m.y) for i,m in enumerate(self.modes)]
            functions = [(i,x,y) for i,x,y in functions if x!=ZERO]
            for ii,(i,x,y) in enumerate(functions):
                for j,z,t in functions[:ii+1]:
                    first = moment(derivative(x),derivative(z))
                    second = moment(x,z)
                    v = (weight/width*first*moment(y,t) if first else F(0))
                    if second:
                        v += weight*width*second*moment(derivative(y),derivative(t))
                    if v:
                        entries.append((i,j,v))
                        self.gram[i,j]=self.gram.get((i,j),F(0))+v
            self.local.append(entries)


class GeometryCache:
    """One route's geometrical data; creating it clears module-level moment caches."""
    def __init__(self):
        clear_geometry_caches()
        self.blocks = {}

    def get(self,a,k,degrees,dual):
        key = (a,k,tuple(degrees),dual)
        if key not in self.blocks:
            self.blocks[key] = BasisGeometry(*key)
        return self.blocks[key]


class Data:
    def __init__(self,alpha,kappa,load,degree):
        self.alpha,self.kappa = alpha,kappa
        self.modes = projected_modes(alpha,load,degree)
        self.lift = []
        for m in self.modes:
            anti = primitive(m.left)
            left = scale(plus((at(anti,1),),scale(anti,-1)),alpha)
            right = scale(primitive(m.right),alpha-1)
            self.lift.append(Mode(left,right,m.y))
        self.raw = tuple(sum((width/material*moment(getattr(v,key),getattr(z,key))*moment(v.y,z.y)
                    for v in self.lift for z in self.lift),F(0))
                    for width,material,key in ((alpha,1,"left"),(1-alpha,kappa,"right")))
        self.linear = {}

    def force(self,mode,dual):
        index = mode,dual
        if index not in self.linear:
            test_y = derivative(mode.y) if dual else mode.y
            source = self.lift if dual else self.modes
            values = []
            for side,(width,material) in zip(("left","right"),((self.alpha,1),(1-self.alpha,self.kappa))):
                s = sum((moment(getattr(mode,side),getattr(f,side))*moment(test_y,f.y)
                         for f in source),F(0))
                values.append(-width*s/material if dual else width*s)
            self.linear[index] = tuple(values)
        return self.linear[index]


def exact_solve(geom,rhs):
    """Exact LDL factorization of the coercive Ritz matrix for completeness checks."""
    n=len(rhs)
    lower=[{} for _ in rhs]
    diagonal=[]
    for i in range(n):
        for j in range(i):
            common=lower[i].keys() & lower[j].keys()
            v=geom.gram.get((i,j),F(0))-sum((lower[i][k]*diagonal[k]*lower[j][k] for k in common),F(0))
            if v:
                lower[i][j]=v/diagonal[j]
        diagonal.append(geom.gram[i,i]-sum((x*x*diagonal[k] for k,x in lower[i].items()),F(0)))
        if diagonal[-1]<=0:
            raise ArithmeticError("Nonpositive exact Gram pivot")
    z=[]
    for row,value in zip(lower,rhs):
        z.append(value-sum((v*z[j] for j,v in row.items()),F(0)))
    c=[v/d for v,d in zip(z,diagonal)]
    for i in reversed(range(n)):
        for j,v in lower[i].items():
            c[j]-=v*c[i]
    return c


def propose(geom, rhs, bits, exact):
    if exact:
        return exact_solve(geom,rhs),0
    n=len(rhs)
    rows=[[] for _ in rhs]
    for (i,j),v in geom.gram.items():
        if v:
            rows[i].append((j,float(v)))
            if i!=j:
                rows[j].append((i,float(v)))
    diagonal=[1/float(geom.gram[i,i]) for i in range(n)]
    c=[0.0]*n
    residual=list(map(float,rhs))
    z=[x*y for x,y in zip(residual,diagonal)]
    direction=z.copy()
    rz=sum(x*y for x,y in zip(z,residual))
    tolerance=rz*1.e-24
    count=0
    while rz>tolerance and count<4*n+20:
        applied=[sum(a*direction[j] for j,a in row) for row in rows]
        product=sum(a*b for a,b in zip(applied,direction))
        if not product>0 or not isfinite(product):
            return exact_solve(geom,rhs),count
        step=rz/product
        for i in range(n):
            c[i]+=step*direction[i]
            residual[i]-=step*applied[i]
        z=[x*y for x,y in zip(residual,diagonal)]
        updated=sum(x*y for x,y in zip(z,residual))
        direction=[v+updated/rz*d for v,d in zip(z,direction)]
        rz=updated
        count+=1
    unit=1<<bits
    return [F(round(x*unit),unit) for x in c],count


def quadratic(entries, coeff):
    return sum((v*coeff[i]*coeff[j]*(1 if i==j else 2) for i,j,v in entries
                if coeff[i] and coeff[j]),F(0))


def trace_at_interface(geom,coeff):
    result=ZERO
    for m,c in zip(geom.modes,coeff):
        if c and at(m.left,1):
            result=plus(result,scale(m.y,c*at(m.left,1)))
    return result


def exact_quantities(geometries,data,solutions,forces):
    temperature,stream=solutions
    zt,st=(trace_at_interface(g,c) for g,c in zip(geometries,solutions))
    # The horizontal lift starts at the interface, so its trace vanishes there.
    boundary=moment(zt,derivative(st))
    gaps=[]
    primals=[]
    duals=[]
    for side,normal in ((0,1),(1,-1)):
        p=2*sum((c*b[side] for c,b in zip(temperature,forces[0])),F(0))
        p-=quadratic(geometries[0].local[side],temperature)
        j=data.raw[side]-2*sum((c*b[side] for c,b in zip(stream,forces[1])),F(0))
        j+=quadratic(geometries[1].local[side],stream)
        gaps.append(j-p-2*normal*boundary)
        primals.append(p)
        duals.append(j)
    if min(gaps)<0 or sum(gaps)!=sum(duals)-sum(primals):
        raise ArithmeticError("Local flux gaps do not add to the exact primal-dual gap")
    return sum(primals),sum(duals),tuple(gaps)


def corrected_upper(gap,delta):
    return (sqrt_upper(gap)+delta)**2 if delta else gap


class WitnessState:
    def __init__(self, interface, kappa, load="constant", load_degree=6, cache=None,
                 *, exact=False, bits=50):
        self.interface,self.kappa=F(interface),F(kappa)
        if not 0<self.interface<1 or self.kappa<=0 or type(bits) is not int or bits<1:
            raise ValueError("Invalid FEM geometry or rounding precision")
        self.cache=cache if cache is not None else GeometryCache()
        self.load,self.load_degree,self.bits,self.exact=load,load_degree,bits,exact
        self.data=Data(self.interface,self.kappa,load,load_degree)
        self.delta=oscillation(self.interface,self.kappa,load,load_degree)
        self.degrees=(2,2)
        self.steps=0
        self.snapshot=None

    def current(self):
        if self.snapshot is None:
            geometries=[self.cache.get(self.interface,self.kappa,self.degrees,dual) for dual in (False,True)]
            forces=[[self.data.force(m,dual) for m in g.modes] for dual,g in enumerate(geometries)]
            pairs=[propose(g,[sum(v) for v in f],self.bits,self.exact) for g,f in zip(geometries,forces)]
            sols=[pair[0] for pair in pairs]
            primal,dual,gaps=exact_quantities(geometries,self.data,sols,forces)
            gap=sum(gaps)
            upper=corrected_upper(gap,self.delta)
            field=dict(schema="two_patch_Qp_v1",interface=str(self.interface),kappa=str(self.kappa),
                       degrees=list(self.degrees),load_degree=self.load_degree,temperature=list(map(str,sols[0])),
                       stream=list(map(str,sols[1])))
            self.snapshot=dict(primal_score=primal,dual_energy=dual,eta_sq=gap,upper_sq=upper,
                U=root_text(upper,upward=True),degrees=self.degrees,levels=self.steps+1,cells=2,
                local_gaps=gaps,oscillation=self.delta,load_degree=self.load_degree,
                primal_dofs=len(sols[0]),flux_dofs=len(sols[1]),iterations=sum(pair[1] for pair in pairs),
                field=field)
        return self.snapshot

    def refine(self,max_degree=None):
        old=self.current()
        available=[s for s in (0,1) if max_degree is None or self.degrees[s]<max_degree]
        if not available:
            return False
        # At least once every four marks increase a smallest order; both tend to infinity.
        if self.steps%4==3:
            side=min(available,key=lambda s:(self.degrees[s],s))
        else:
            side=max(available,key=lambda s:(old["local_gaps"][s],-self.degrees[s],-s))
        p=list(self.degrees)
        p[side]+=1
        self.degrees=tuple(p)
        self.steps+=1
        self.snapshot=None
        return True


def get_witness(interface,kappa,load="constant",load_degree=6,*,state=None,exact=False,bits=50):
    if state is None:
        return WitnessState(interface,kappa,load,load_degree,exact=exact,bits=bits)
    if "geometry" not in state:
        state["geometry"]=GeometryCache()
    source=tuple(projected_modes(interface,load,load_degree)) if isinstance(load,(list,tuple)) else load
    key=(F(interface),F(kappa),source,load_degree,bits,exact)
    witnesses=state.setdefault("witnesses",{})
    if key not in witnesses:
        witnesses[key]=WitnessState(interface,kappa,load,load_degree,state["geometry"],exact=exact,bits=bits)
    return witnesses[key]


def solve_fem(interface,kappa,target_sq,*,load="constant",state=None,return_field=True,
              load_degree=6,max_degree=12,exact=False,bits=50):
    start=perf_counter()
    target=F(target_sq)
    if target<=0 or type(max_degree) is not int or max_degree<2:
        raise ValueError("Need a positive squared target and polynomial order at least two")
    while load=="reciprocal" and 64*oscillation(interface,kappa,load,load_degree)**2>target:
        load_degree+=1
    model=get_witness(interface,kappa,load,load_degree,state=state,exact=exact,bits=bits)
    reused=model.snapshot is not None and model.snapshot["upper_sq"]<=target
    history=[]
    while True:
        r=model.current()
        history.append({k:r[k] for k in ("degrees","eta_sq","upper_sq","local_gaps","primal_dofs","flux_dofs",
                                         "primal_score","dual_energy","iterations")})
        if r["upper_sq"]<=target or not model.refine(max_degree):
            break
    result=dict(r,decision="certified" if r["upper_sq"]<=target else "budget_exhausted",
                target_sq=target,reused=reused,history=history)
    if not return_field:
        del result["field"]
    result["seconds"]=perf_counter()-start
    return result


def audit_field(interface,kappa,field,load="constant"):
    """Reconstruct the serialized conforming bases and exactly integrate their energy."""
    a,k=F(interface),F(kappa)
    if (field["schema"]!="two_patch_Qp_v1" or (F(field["interface"]),F(field["kappa"]))!=(a,k)
            or len(field["degrees"])!=2 or any(type(p) is not int or p<2 for p in field["degrees"])):
        raise ValueError("Field does not match the fitted geometry")
    degrees=tuple(field["degrees"])
    data=Data(a,k,load,field["load_degree"])
    cache=GeometryCache()
    g=[cache.get(a,k,degrees,dual) for dual in (False,True)]
    cs=[tuple(map(F,field[key])) for key in ("temperature","stream")]
    if any(len(c)!=len(geom.modes) for c,geom in zip(cs,g)):
        raise ValueError("Invalid number of finite-element coefficients")
    forces=[[data.force(m,dual) for m in geom.modes] for dual,geom in enumerate(g)]
    primal,dual,gaps=exact_quantities(g,data,cs,forces)
    delta=oscillation(a,k,load,field["load_degree"])
    eta=sum(gaps)
    up=corrected_upper(eta,delta)
    return dict(primal_score=primal,dual_energy=dual,local_gaps=gaps,eta_sq=eta,oscillation=delta,
                upper_sq=up,U=root_text(up,upward=True),degrees=degrees)
