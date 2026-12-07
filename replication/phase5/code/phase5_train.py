"""Fit a boundary-conforming, single-hidden-layer tanh network by Ritz energy.

Inputs are x or y. Every hidden neuron has one active coordinate. Its output
weight is learned jointly with the output bias. A fixed boundary bubble enforces
the four zero traces. Hidden weights and biases are selected by discrete variable
projection: add the activation giving the greatest Ritz decrease after refitting
all output weights. No exact solution, Fourier coefficients or error labels enter.
"""

import argparse
import csv
import json
from decimal import Decimal as D, ROUND_HALF_EVEN, localcontext
from fractions import Fraction as F
from functools import cache
from pathlib import Path


HERE = Path(__file__).resolve().parent
SLOPES = (2, 4, 8, 12, 16)
CENTERS = (F(1,8), F(1,4), F(3,8), F(1,2), F(5,8), F(3,4), F(7,8))
Q = D(1_000_000_000)


def decimal(value):
    q = F(value)
    return D(q.numerator)/D(q.denominator)


def quantized(value):
    return F(int((value*Q).to_integral_value(rounding=ROUND_HALF_EVEN)), int(Q))


class RitzGrid:
    def __init__(self, cells_per_half, kappa, load, interface=F(1,2)):
        if cells_per_half % 2 or cells_per_half < 2:
            raise ValueError("Each Simpson rule needs an even positive number of cells")
        if not 0 < interface < 1 or kappa <= 0 or load not in ('constant', 'linear_y', 'split_y'):
            raise ValueError("Unsupported interface, material, or load")
        self.kappa, self.load = decimal(kappa), load
        self.interface = interface
        self.values = cache(self._values)
        self.integrals = cache(self._integrals)
        self.products = cache(self._products)
        self.grids = []
        for a,b in ((F(0),interface),(interface,F(1)),(F(0),F(1))):
            n = cells_per_half if (a,b) != (0,1) else 2*cells_per_half
            h = decimal((b-a)/n)
            coordinates = [decimal(a+(b-a)*i/n) for i in range(n+1)]
            weights = [(1 if i in (0,n) else 4 if i%2 else 2)*h/3 for i in range(n+1)]
            self.grids.append((coordinates,weights))

    def _values(self, axis_grid, feature):
        nodes, _ = self.grids[axis_grid]
        values, gradients = [], []
        for z in nodes:
            val, grad = D(1), D(0)
            if feature is not None:
                slope, shift = map(decimal, feature)
                e = (2*(slope*z+shift)).exp()
                val = (e-1)/(e+1)
                grad = slope*(1-val*val)
            b = z*(1-z)
            values.append(b*val)
            gradients.append((1-2*z)*val+b*grad)
        return values, gradients

    def _integrals(self, axis_grid, feature):
        nodes, weights = self.grids[axis_grid]
        values, _ = self.values(axis_grid, feature)
        return sum(w*v for w,v in zip(weights,values)), sum(2*z*w*v for z,w,v in zip(nodes,weights,values))

    def _products(self, axis_grid, first, second):
        _, weights = self.grids[axis_grid]
        f,df = self.values(axis_grid, first)
        g,dg = self.values(axis_grid, second)
        return sum(w*a*b for w,a,b in zip(weights,f,g)), sum(w*a*b for w,a,b in zip(weights,df,dg))

    def stiffness(self, m, n):
        y,dy = self.products(2,m[1],n[1])
        val = D(0)
        for side, k in ((0,1),(1,self.kappa)):
            x,dx = self.products(side,m[0],n[0])
            val += k*(dx*y+x*dy)
        return val

    def forcing(self, m):
        iy, i2y = self.integrals(2, m[1])
        val = D(0)
        for side in (0,1):
            ix, _ = self.integrals(side,m[0])
            linear = self.load == 'linear_y' or (self.load == 'split_y' and side == 1)
            val += ix*(i2y if linear else iy)
        return val

    def objective(self, modes, coeffs):
        return sum(c*(sum(d*self.stiffness(m,n) for n,d in zip(modes,coeffs))-2*self.forcing(m))
                   for m,c in zip(modes,coeffs))


def forward(L, rhs):
    y = []
    for i,row in enumerate(L):
        y.append((rhs[i]-sum(a*b for a,b in zip(row[:i],y)))/row[i])
    return y


def solve_lower_transpose(L, b):
    x = list(b)
    for i in reversed(range(len(x))):
        x[i] = (b[i]-sum(L[j][i]*x[j] for j in range(i+1,len(x))))/L[i][i]
    return x


def serialize(modes, coeffs, load, kappa, interface):
    x = list(dict.fromkeys([None]+[m[0] for m in modes]))
    y = list(dict.fromkeys([None]+[m[1] for m in modes]))
    def feature(item):
        return None if item is None else dict(weight=str(item[0]), bias=str(item[1]))
    return dict(schema=1, architecture="separable_tanh", load=load, kappa=str(kappa),
                interface=str(interface), x_features=[feature(z) for z in x],
                y_features=[feature(z) for z in y],
                terms=[dict(ix=x.index(m[0]),iy=y.index(m[1]),coefficient=str(c)) for m,c in zip(modes,coeffs)])


def fit(load, kappa, interface, neurons, cells=32):
    with localcontext() as ctx:
        ctx.prec = 45
        return fit_grid(load, kappa, interface, neurons, cells)


def fit_grid(load, kappa, interface, neurons, cells):
    if neurons < 0:
        raise ValueError('The hidden layer size must be nonnegative')
    g = RitzGrid(cells, kappa, load, interface)
    fine = RitzGrid(2*cells, kappa, load, interface)
    candidates = [(None,None)]
    for axis in (0,1):
        for w in SLOPES:
            for center in CENTERS:
                activation = (F(w),-w*center)
                candidates.append((activation,None) if axis == 0 else (None,activation))
    modes, L, orth_rhs, history = [], [], [], []
    for stage in range(neurons+1):
        eligible = [(None,None)] if stage==0 else [m for m in candidates if m not in modes]
        best = None
        for candidate in eligible:
            row = forward(L,[g.stiffness(candidate,m) for m in modes])
            norm = g.stiffness(candidate,candidate)-sum(z*z for z in row)
            if norm <= D('1e-25'):
                continue
            residual = g.forcing(candidate)-sum(a*b for a,b in zip(row,orth_rhs))
            gain = residual*residual/norm
            if best is None or gain > best[0]:
                best = gain,candidate,row,norm.sqrt(),residual
        if best is None:
            raise ValueError('The candidate dictionary has no more independent neurons')
        gain, m, row, root, residual = best
        modes.append(m)
        L.append(row + [root])
        orth_rhs.append(residual/root)
        coeffs = list(map(quantized, solve_lower_transpose(L, orth_rhs)))
        rounded = list(map(decimal, coeffs))
        train_value = g.objective(modes, rounded)
        fine_value = fine.objective(modes, rounded)
        history.append(dict(stage=stage,active_axis='bias' if m==(None,None) else 'x' if m[0] else 'y',
                            weight=str((m[0] or m[1] or (0,0))[0]),bias=str((m[0] or m[1] or (0,0))[1]),
                            training_gain=str(gain),training_ritz=str(train_value),check_ritz=str(fine_value),
                            max_quadrature_disagreement=str(abs(train_value-fine_value))))
    return serialize(modes, coeffs, load, kappa, interface), history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load',choices=('constant','linear_y','split_y'),default='constant')
    parser.add_argument('--kappa',type=F,default=F(2))
    parser.add_argument('--interface',type=F,default=F(1,2))
    parser.add_argument('--neurons',type=int,default=4)
    parser.add_argument('--cells',type=int,default=32)
    parser.add_argument('--output-stem')
    args=parser.parse_args()
    network,history=fit(args.load,args.kappa,args.interface,args.neurons,args.cells)
    for row in history:
        print(row['stage'],row['active_axis'],row['weight'],row['bias'],row['check_ritz'])
    if args.output_stem:
        if not args.output_stem.isidentifier():
            parser.error('Use an identifier as the output stem')
        (HERE/f'phase5_weights_{args.output_stem}.json').write_text(json.dumps(network,indent=2)+'\n',
                                                                   encoding='utf-8',newline='\r\n')
        with (HERE/f'phase5_train_{args.output_stem}.csv').open('w',encoding='utf-8',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
