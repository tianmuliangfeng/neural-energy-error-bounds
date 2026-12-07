"""Variable-projection L-BFGS for discrete Ritz energy, using only the standard library."""

from fractions import Fraction
from math import cos, isfinite, pi, sqrt, tanh

from phase5_train import forward, solve_lower_transpose
from phase6_train import freeze, set_output


NX, NY = 10, 16
BUDGET = 144
RIDGE = 1e-10
SCALES = [3.,3.,2.]*4+[0.6]*20
LIMITS = [28.,28.,28.]*4+[5.]*20


def gauss(n):
    """Approximate Gauss nodes in [0,1] for training only."""
    nodes = []
    for i in range(1,n+1):
        x = cos(pi*(i-.25)/(n+.5))
        for _ in range(12):
            p, last = x, 1.
            for j in range(2,n+1):
                p,last = ((2*j-1)*x*p-(j-1)*last)/j,p
            derivative = n*(x*p-last)/(x*x-1)
            dx = p/derivative
            x -= dx
            if abs(dx)<2e-16:
                break
        nodes.append(((1+x)/2,1/((1-x*x)*derivative**2)))
    return list(reversed(nodes))


def quadrature(net,sides,nx,ny):
    interface, kappa = float(Fraction(net["interface"])), float(Fraction(net["kappa"]))
    qrule, yrule = gauss(nx), gauss(ny)
    points = []
    for (q0,q1,slope), (length,a) in zip(sides, ((interface,1.),(1-interface,kappa))):
        for t,wt in qrule:
            q = q0+(q1-q0)*t
            for y,wy in yrule:
                bq,by = q*(1-q), y*(1-y)
                w = wt*wy*length
                points.append((q,y,bq*by,(1-2*q)*by,bq*(1-2*y),w,w*a*slope*slope,w*a))
    return points


def unpack(net):
    return [v for row,b in zip(net["W1"],net["b1"]) for v in [*row,b]] + [
        v for row,b in zip(net["W2"],net["b2"]) for v in [*row,b]]


def assign(net, parameters):
    net["W1"] = [parameters[i:i+2] for i in range(0,12,3)]
    net["b1"] = parameters[2:12:3]
    net["W2"] = [parameters[i:i+4] for i in range(12,32,5)]
    net["b2"] = parameters[16:32:5]


def dot(u,v):
    return sum(a*b for a,b in zip(u,v))


def linear_fit(parameters, grid):
    """Solve the small regularized readout and retain the spatial derivatives."""
    first = [parameters[i:i+3] for i in range(0,12,3)]
    second = [parameters[i:i+5] for i in range(12,32,5)]
    gram = [[0.]*(i+1) for i in range(5)]
    forcing = [0.]*5
    tape = []
    for q,y,b,bq,by,w,aq,ay in grid:
        h1, hq1, hy1 = [], [], []
        for u,v,offset in first:
            h = tanh(u*q+v*y+offset)
            d = 1-h*h
            h1.append(h)
            hq1.append(d*u)
            hy1.append(d*v)
        h2, zq, zy, dq, dy = [], [], [], [bq], [by]
        for u,v,p,r,offset in second:
            h = tanh(u*h1[0]+v*h1[1]+p*h1[2]+r*h1[3]+offset)
            d = 1-h*h
            x = u*hq1[0]+v*hq1[1]+p*hq1[2]+r*hq1[3]
            t = u*hy1[0]+v*hy1[1]+p*hy1[2]+r*hy1[3]
            h2.append(h)
            zq.append(x)
            zy.append(t)
            dq.append(bq*h+b*d*x)
            dy.append(by*h+b*d*t)
        forcing[0] += w*b
        for i in range(4):
            forcing[i+1] += w*b*h2[i]
        for i,row in enumerate(gram):
            x,t = aq*dq[i], ay*dy[i]
            for j in range(i+1):
                row[j] += x*dq[j]+t*dy[j]
        tape.append((h1,hq1,hy1,h2,zq,zy,dq,dy))
    L = []
    for i,row in enumerate(gram):
        p = forward(L,row[:i])
        L.append(p+[sqrt(row[i]+RIDGE-dot(p,p))])
    coeff = solve_lower_transpose(L,forward(L,forcing))
    return -dot(coeff,forcing), coeff, tape, first, second


def value_gradient(parameters, grid):
    """Reverse differentiation of the field and its two spatial derivatives.

    The readout is stationary for this objective including its quadratic ridge.
    Therefore its derivative with respect to the hidden weights drops out.
    """
    value, c, tape, first, second = linear_fit(parameters,grid)
    grad = [0.]*32
    for point, features in zip(grid,tape):
        q,y,b,bq,by,w,aq,ay = point
        h1,hq1,hy1,h2,zq,zy,dq,dy = features
        x,t = aq*dot(c,dq), ay*dot(c,dy)
        A,X,Y = 2*(x*bq+t*by-w*b), 2*x*b, 2*t*b
        a1,x1,y1 = [0.]*4,[0.]*4,[0.]*4
        for j,h in enumerate(h2):
            factor = c[j+1]*(1-h*h)
            az = factor*(A-2*h*(X*zq[j]+Y*zy[j]))
            ax,ay2 = factor*X, factor*Y
            index = 12+5*j
            for i,weight in enumerate(second[j][:4]):
                grad[index+i] += az*h1[i]+ax*hq1[i]+ay2*hy1[i]
                a1[i] += az*weight
                x1[i] += ax*weight
                y1[i] += ay2*weight
            grad[index+4] += az
        for i,(u,v,_) in enumerate(first):
            h = h1[i]
            d = 1-h*h
            az = d*(a1[i]-2*h*(x1[i]*u+y1[i]*v))
            grad[3*i] += az*q+d*x1[i]
            grad[3*i+1] += az*y+d*y1[i]
            grad[3*i+2] += az
    return value, grad, c


def direction(g, history):
    p = g.copy()
    alphas = []
    for s,y,sy in reversed(history):
        alpha = dot(s,p)/sy
        p = [a-alpha*b for a,b in zip(p,y)]
        alphas.append(alpha)
    if history:
        _,last_y,sy = history[-1]
        mult = sy/dot(last_y,last_y)
    else:
        mult = .25/max(1e-20,max(map(abs,p)))
    p = [v*mult for v in p]
    for (s,y,sy),alpha in zip(history,reversed(alphas)):
        mult = alpha-dot(y,p)/sy
        p = [a+mult*b for a,b in zip(p,s)]
    return [-a for a in p]


def fit_improved(net, sides):
    """Use a fixed cap including rejected line-search trials, then refit the readout."""
    grid = quadrature(net,sides,NX,NY)
    p = [a/b for a,b in zip(unpack(net),SCALES)]
    def evaluate(point):
        params = [u*v for u,v in zip(point,SCALES)]
        loss,g,c = value_gradient(params,grid)
        return loss,[a*b for a,b in zip(g,SCALES)],c
    loss,g,c = evaluate(p)
    set_output(net,c)
    initial = freeze(net)
    records = [dict(evaluation=1,accepted=True,discrete_regularized_ritz=loss)]
    history = []
    calls = 1
    while calls<BUDGET:
        d = direction(g,history)
        if dot(g,d)>=0:
            history = []
            d = direction(g,history)
        step = 1.
        accepted = False
        for _ in range(16):
            if calls>=BUDGET:
                break
            trial = [min(limit/scale,max(-limit/scale,v+step*z))
                     for v,z,limit,scale in zip(p,d,LIMITS,SCALES)]
            change = [v-u for u,v in zip(p,trial)]
            descent = dot(g,change)
            new_loss,new_g,_ = evaluate(trial)
            calls += 1
            accepted = (descent < 0 and isfinite(new_loss) and new_loss < loss
                        and new_loss <= loss + 1e-4*descent)
            records.append(dict(evaluation=calls,accepted=accepted,discrete_regularized_ritz=new_loss))
            if accepted:
                y = [v-u for u,v in zip(g,new_g)]
                sy = dot(change,y)
                if sy > 1e-12*sqrt(dot(change,change)*dot(y,y)) and sy>1e-32:
                    history = (history+[(change,y,sy)])[-8:]
                p,g,loss = trial,new_g,new_loss
                break
            step *= .5
        if not accepted:
            if history:
                history = []
            else:
                break
    parameters = [a*b for a,b in zip(p,SCALES)]
    assign(net,parameters)
    loss,c,_,_,_ = linear_fit(parameters,quadrature(net,sides,2*NX,2*NY))
    set_output(net,c)
    records.append(dict(evaluation="fine_output_refit",accepted=True,discrete_regularized_ritz=loss))
    return initial,freeze(net),records
