"""Variable-projection Ritz training of both layers of a 2-4-4-1 tanh field."""

import argparse
import csv
import io
import json
from copy import deepcopy
from fractions import Fraction as F
from math import fsum, sqrt, tanh
from pathlib import Path

from phase5_train import forward, solve_lower_transpose


HERE = Path(__file__).resolve().parent
HADAMARD = ((1,1,1,1),(1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1))


def warm_start(stem):
    shallow = json.loads((HERE/f"phase5_weights_{stem}.json").read_bytes())
    return initial_network(shallow)


def initial_network(shallow):
    """Lift four learned axis features into the dense Hadamard initialization."""
    if shallow["load"] != "constant":
        raise ValueError("The two-layer training functional uses a constant unit load")
    rows, bias = [], []
    for term in shallow["terms"]:
        ix, iy = term["ix"], term["iy"]
        if not (ix or iy):
            continue
        if ix and iy:
            raise ValueError("Warm start needs an additive shallow network")
        f = shallow["x_features"][ix] if ix else shallow["y_features"][iy]
        w = float(F(f["weight"]))
        rows.append([w,0.] if ix else [0.,w])
        bias.append(float(F(f["bias"])))
    if len(rows) != 4:
        raise ValueError("The registered experiment needs four learned hidden units")
    return dict(schema=1,architecture="dense_tanh2",interface=shallow["interface"],
                kappa=shallow["kappa"],load=shallow["load"],W1=rows,b1=bias,
                W2=[[s/4 for s in row] for row in HADAMARD],b2=[0.]*4,
                w3=[0.]*4,b3=0.)


def simpson(l,r,n):
    return [(l+(r-l)*i/n,(r-l)*(1 if i in (0,n) else 4 if i%2 else 2)/(3*n))
            for i in range(n+1)]


def train_grid(net,cells):
    a = float(F(net["interface"]))
    grid = []
    for lo,hi,k in ((0.,a,1.),(a,1.,float(F(net["kappa"])))):
        for x,wx in simpson(lo,hi,cells):
            for y,wy in simpson(0.,1.,2*cells):
                bx,by=x*(1-x),y*(1-y)
                grid.append((x,y,bx*by,(1-2*x)*by,bx*(1-2*y),wx*wy,k))
    return grid


def layer_activations(net,x,y):
    """Return second-layer values and gradients before the output layer."""
    h1 = [tanh(row[0]*x+row[1]*y+b) for row,b in zip(net["W1"],net["b1"])]
    hx,hy = [],[]
    for h,(a,b) in zip(h1,net["W1"]):
        d = 1-h*h
        hx.append(a*d)
        hy.append(b*d)
    vals,xs,ys = [],[],[]
    for row,b in zip(net["W2"],net["b2"]):
        h = tanh(b + sum(w*v for w,v in zip(row,h1)))
        deriv = 1-h*h
        vals.append(h)
        xs.append(deriv*sum(w*v for w,v in zip(row,hx)))
        ys.append(deriv*sum(w*v for w,v in zip(row,hy)))
    return vals,xs,ys


def gram_system(net,grid):
    size=len(net["b2"])+1
    rhs = [0.]*size
    gram = [[0.]*(i+1) for i in range(size)]
    for x,y,b,bx,by,weight,kappa in grid:
        vals,dx,dy = layer_activations(net,x,y)
        vx = [bx]+[bx*h+b*d for h,d in zip(vals,dx)]
        vy = [by]+[by*h+b*d for h,d in zip(vals,dy)]
        rhs[0] += weight*b
        for i,h in enumerate(vals,1):
            rhs[i] += weight*b*h
        for i,row in enumerate(gram):
            wx,wy = weight*kappa*vx[i],weight*kappa*vy[i]
            for j in range(i+1):
                row[j] += wx*vx[j]+wy*vy[j]
    return gram,rhs


def fit_output(net,grid):
    gram,rhs=gram_system(net,grid)
    L=[]
    for i,row in enumerate(gram):
        p=forward(L,row[:i])
        L.append(p+[sqrt(row[i]-sum(z*z for z in p))])
    c=solve_lower_transpose(L,forward(L,rhs))
    return -fsum(b*v for b,v in zip(rhs,c)),c


def set_output(net,c):
    net["b3"],net["w3"] = c[0],c[1:]


def freeze(net):
    def rational(x):
        if isinstance(x,list):
            return [rational(w) for w in x]
        return str(F(round(x*10**9),10**9))
    return {k:rational(v) if k in ("W1","b1","W2","b2","w3","b3") else v
            for k,v in net.items()}


def train(stem):
    return fit_hidden_and_output(warm_start(stem))


def fit_hidden_and_output(net):
    """Train both hidden layers and the readout, mutating the supplied initialization."""
    grid=train_grid(net,12)
    loss,coeff=fit_output(net,grid)
    set_output(net,coeff)
    initial=freeze(net)
    log=[]
    def event(sweep,key,i,j,step):
        log.append(dict(sweep=sweep,block=key,row=i,col=j,update=step,
                        discrete_ritz=f"{loss:.13f}"))
    event(0,"warm_start","","","")
    for sweep in (1,2):
        for key in ("W1","b1","W2","b2"):
            magnitude = (0.125 if key.endswith("1") else 0.03125)/sweep
            for i,row in enumerate(net[key]):
                parameters = row if isinstance(row,list) else net[key]
                for j in range(len(row) if isinstance(row,list) else 1):
                    at = j if isinstance(row,list) else i
                    start=parameters[at]
                    best,delta,best_output=loss,0.,coeff
                    for sign in (-1,1):
                        parameters[at]=start+sign*magnitude
                        value,tentative=fit_output(net,grid)
                        if value < best-1e-14:
                            best,delta,best_output=value,sign*magnitude,tentative
                    parameters[at]=start+delta
                    loss,coeff=best,best_output
                    set_output(net,coeff)
                    event(sweep,key,i,j if isinstance(row,list) else "",delta)
    # More Simpson cells for the final output fit, with hidden layers held fixed.
    loss,coeff=fit_output(net,train_grid(net,32))
    set_output(net,coeff)
    event(3,"output_refit_32","","","")
    result=freeze(net)
    assert result["W1"]!=initial["W1"] and result["W2"]!=initial["W2"]
    assert any(F(c) and sum(bool(F(w)) for w in row)>=2 for row,c in zip(result["W2"],result["w3"]))
    return initial,result,log


def spike_network(net):
    """Keep the centered predictor and add a narrow feature created by layer two."""
    sp=deepcopy(net)
    sp["W1"].append(["4","0"])
    sp["b1"].append("-1")
    for row in sp["W2"]:
        row.append("0")
    for shift,c in (("2","1/32"),("-2","-1/32")):
        sp["W2"].append(["0"]*(len(sp["b1"])-1)+["128"])
        sp["b2"].append(shift)
        sp["w3"].append(c)
    return sp


def json_text(obj):
    return json.dumps(obj,indent=2)+"\n"


def outputs(stem):
    init,trained,log=train(stem)
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=log[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(log)
    result={f"phase6_train_initial_{stem}.json":json_text(init),
            f"phase6_weights_{stem}.json":json_text(trained),
            f"phase6_train_{stem}.csv":stream.getvalue()}
    if stem=="centered":
        result["phase6_weights_spike.json"]=json_text(spike_network(trained))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="write rebuilt weights and training histories")
    parser.add_argument("--case",choices=("centered","offcenter","all"),default="all")
    args=parser.parse_args()
    for stem in (("centered","offcenter") if args.case=="all" else (args.case,)):
        for name,content in outputs(stem).items():
            path=HERE/name
            if args.write:
                path.write_text(content,encoding="utf-8",newline="\n")
            elif path.read_text(encoding="utf-8")!=content:
                raise ValueError(f"Retraining differed in {name}")
        print(stem,"frozen" if args.write else "reproduced",flush=True)
