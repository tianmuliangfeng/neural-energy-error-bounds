"""Measure panel/box cost and sample directional density derivatives (diagnostics only)."""
import argparse
from copy import copy
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from full_certify import HERE, activate, describe, environment, new_integral
from train import store


ORDER=12


def multiply(a,b):
    return [sum(a[j]*b[k-j] for j in range(k+1)) for k in range(len(a))]


def plus(a,b):
    return [x+y for x,y in zip(a,b,strict=True)]


def lin(a):
    return [a]+[np.zeros_like(a) for _ in range(ORDER)]


def layer_tanh(z):
    th=[np.tanh(z[0])]
    ds=[1-th[0]**2]
    for k in range(1,len(z)):
        th.append(sum(j*z[j]*ds[k-j] for j in range(1,k+1))/k)
        ds.append(-sum(th[j]*th[k-j] for j in range(k+1)))
    return th,ds


def invert(z):
    f=[1/z[0]]
    for k in range(1,len(z)):
        f.append(-sum(z[j]*f[k-j] for j in range(1,k+1))/z[0])
    return f


def sampled(data,rect,right,axis,coeffs,grid):
    """Float64 signed Taylor arithmetic, coefficient h^12*d^12/dz^12/12!."""
    from deep_verified import parameters
    layers,(readout,bias)=parameters(data["network"])
    lo,hi,btm,top=map(float,rect)
    tx,yy=np.meshgrid(np.linspace(lo,hi,grid),np.linspace(btm,top,grid),indexing="ij")
    xy=np.stack((tx.ravel(),yy.ravel()),axis=1)
    field=lin(xy)
    field[1][:,axis]=(hi-lo,top-btm)[axis]
    dt=lin(np.broadcast_to(np.array([1.,0.]),xy.shape))
    dy=lin(np.broadcast_to(np.array([0.,1.]),xy.shape))
    for layer in layers:
        weights=np.array([row for row,_ in layer],dtype=float)
        pre=[x @ weights.T for x in field]
        pre[0]+=np.array([b for _,b in layer],dtype=float)
        field,dsech=layer_tanh(pre)
        dt=multiply(dsech,[x @ weights.T for x in dt])
        dy=multiply(dsech,[x @ weights.T for x in dy])
    readout=np.array(readout,dtype=float)
    field,dt,dy=([x @ readout for x in jet] for jet in (field,dt,dy))
    field[0]+=float(bias)
    tt, y=lin(xy[:,0]),lin(xy[:,1])
    tt[1]=np.full_like(tt[0],hi-lo if axis==0 else 0.)
    y[1]=np.full_like(y[0],top-btm if axis==1 else 0.)
    def bubble(j):
        v=plus(j,[-x for x in multiply(j,j)])
        d=[-2*x for x in j]
        d[0]+=1
        return v,d
    bx,dx=bubble(tt)
    by,db=bubble(y)
    bb=multiply(bx,by)
    v=multiply(bb,field)
    gx=plus(multiply(multiply(dx,by),field),multiply(bb,dt))
    gy=plus(multiply(multiply(bx,db),field),multiply(bb,dy))
    cx,cy,j=map(float,coeffs)
    if data["load"]=="constant":
        fv=v
    else:
        alpha,kappa=float(F(data["interface"])),float(F(data["kappa"]))
        offset=alpha*(1-kappa) if data["coordinate"]=="resistance" and right else 0.
        # The volume multiplier j equals dx/dt in both coordinate systems.
        denom=[j*x+z for x,z in zip(tt,y,strict=True)]
        denom[0]+=1+offset
        fv=multiply(invert(denom),v)
    k=ORDER
    val=sum(cx*gx[i]*gx[k-i]+cy*gy[i]*gy[k-i] for i in range(k+1))-2*j*fv[k]
    return float(np.abs(val).max())


def units(engine):
    """Time four interior rectangles separately; panel time divided by 36 includes assembly."""
    elapsed={k:0. for k in ("panels_seconds","boxes_seconds")}
    count=0
    for _,right,rect,_ in list(engine.queue):
        lo,hi,y0,y1=rect
        for begin,end in [(F(1,8),F(3,8)),(F(5,8),F(7,8))]:
            part=(lo+begin*(hi-lo),lo+end*(hi-lo),y0+begin*(y1-y0),y0+end*(y1-y0))
            start=perf_counter()
            engine.jets.directional(part,right)
            elapsed["boxes_seconds"]+=perf_counter()-start
            start=perf_counter()
            engine.panel(part,right)
            elapsed["panels_seconds"]+=perf_counter()-start
            count+=1
    return dict(rectangles=count,nodes=count*36,**elapsed)


def check_signed_jets():
    # The kth derivative of tanh is P_k(tanh z), with P_{k+1}=(1-t^2)P'_k.
    z=lin(np.array([0.125]))
    z[1][:]=0.7
    jets,_=layer_tanh(z)
    p=np.polynomial.Polynomial([0.,1.])
    for k,j in enumerate(jets):
        expected=p(math.tanh(0.125))*0.7**k/math.factorial(k)
        if not math.isclose(float(j[0]),expected,rel_tol=1e-11,abs_tol=1e-13):
            raise ArithmeticError("Signed tanh jet failed polynomial derivative check")
        p=p.deriv()*np.polynomial.Polynomial([1.,0.,-1.])
    data=dict(interface="1/3",kappa="8",coordinate="physical",load="reciprocal",
              network=dict(architecture="dense_tanh2",W1=[[0,0]],b1=[0],W2=[[0]],b2=[0],w3=[0],b3=1))
    rect=(F(0),F(1,3),F(0),F(1))
    x,y=np.meshgrid(np.linspace(0,1/3,5),np.linspace(0,1,5),indexing="ij")
    # v=B(x)B(y). The gradient energy is polynomial with zero 12th derivative.
    # Division of B(x) by x+c leaves the remainder B(-c); interchange x,y
    # for the second direction. Both normalized derivatives are explicit.
    for axis,other,h in [(0,y,1/3),(1,x,1.)]:
        c=1+other
        expected=np.max(2*other*(1-other)*c*(1+c)/(1+x+y)**13)*h**12
        actual=sampled(data,rect,False,axis,(1,1,1),5)
        if not math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-16):
            raise ArithmeticError("Signed density jet failed reciprocal polynomial check")


def one(path,grid,record_units=True):
    data,meta=describe(path)
    engine=new_integral(data)
    j=copy(engine.jets)
    # Isolate the kth-order majorant in the original pair of sums. A zero
    # first-derivative multiplier and unit kth-order multiplier give area*M_k.
    j.b,j.h=F(0),F(1)
    rows=[]
    for _,right,rect,_ in engine.queue:
        lo,hi,y0,y1=rect
        area=(hi-lo)*(y1-y0)
        cert=j.directional(rect,right)
        for axis in (0,1):
            h=(hi-lo,y1-y0)[axis]
            upper=cert[axis]/(area*h**ORDER)
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                estimate=sampled(data,rect,right,axis,j.coefficients[right],grid)/float(h**ORDER)
            finite=math.isfinite(estimate)
            if finite and F(estimate)>upper*(1+F(1,10**8))+F(1,10**12):
                raise ArithmeticError("Sampled signed coefficient exceeds stored majorant; investigate")
            try:
                quotient=float(upper/F(estimate)) if finite and estimate else None
            except OverflowError:
                quotient=None
            rows.append(dict(material="right" if right else "left",axis=("t","y")[axis],
                        rigorous_derivative_div_factorial_upper=str(upper),
                        sampled_max=estimate if finite else None,upper_over_sampled=quotient))
    return dict(field=meta,directions=rows,unit_costs=units(engine) if record_units else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weight",type=Path,nargs="+")
    p.add_argument("--grid",type=int,default=17)
    p.add_argument("--measure",action="store_true")
    p.add_argument("--output",type=Path,default=HERE/"pilot"/"diagnostics.json")
    args=p.parse_args()
    if args.grid<2:
        p.error("grid must contain at least two axis points")
    activate()
    check_signed_jets()
    if args.weight:
        paths=args.weight
    else:
        data=json.loads((HERE/"cpu_probe"/"timing.json").read_text(encoding="utf-8"))
        paths=[HERE/"cpu_probe"/r["file"] for r in data["records"]]
    if args.measure:
        env=environment("C sampled derivatives and unit timings","cpu",precision="binary64 diagnostic; 70-bit verified derivative bound")
        results=[one(path,args.grid) for path in paths]
        store(args.output,dict(hardware=env,grid_points_per_material=args.grid**2,
            meaning="Two individual initial material panels; max absolute directional twelfth derivative divided by 12!. Numerator verifies all points. Denominator samples a uniform grid with signed floating Taylor arithmetic (automatic differentiation). Its quotient is a diagnostic. Unit times measure four directional remainder evaluations and four full 36-node integrations after bootstrap, not isolated scalar evaluations.",
            records=results))
    else:
        saved=json.loads(args.output.read_text(encoding="utf-8"))
        assert saved["grid_points_per_material"]==args.grid**2
        for path,orig in zip(paths,saved["records"],strict=True):
            assert orig["field"]["sha256"]==sha256(path.read_bytes()).hexdigest()
            new=one(path,args.grid,record_units=False)
            for old,now in zip(orig["directions"],new["directions"],strict=True):
                assert old["rigorous_derivative_div_factorial_upper"]==now["rigorous_derivative_div_factorial_upper"]
                if old["sampled_max"] is None or now["sampled_max"] is None:
                    assert old["sampled_max"] is now["sampled_max"]
                else:
                    assert math.isclose(old["sampled_max"],now["sampled_max"],rel_tol=1e-8,abs_tol=1e-12)
    print("Checked",len(paths),"networks at",args.grid**2,"diagnostic nodes per material")


if __name__=="__main__":
    main()
