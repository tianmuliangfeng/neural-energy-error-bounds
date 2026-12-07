"""Train an oblique tanh unit and refit every output weight by the Ritz objective.

Start with the four learned axis-wise units in phase5_weights_centered.json.
Score a fixed list of oblique hidden neurons by their energy improvement after
orthogonalization against the initial network. This is a grid search for hidden
weights and bias followed by unconstrained linear training of the full output.
All integrals used for fitting are composite Simpson quadrature. Certification
is separate and consumes only the resulting rational weight file and PDE data.
"""

import argparse
import csv
import io
import json
from decimal import localcontext
from fractions import Fraction as F

from phase5_train import D, HERE, RitzGrid, decimal, forward, quantized, solve_lower_transpose


def axis_modes(net):
    def feature(x):
        return None if x is None else (F(x['weight']), F(x['bias']))

    x = list(map(feature, net['x_features']))
    y = list(map(feature, net['y_features']))
    modes = [(x[t['ix']], y[t['iy']]) for t in net['terms']]
    if any(left is not None and right is not None for left, right in modes):
        raise ValueError('The initial network must be additive')
    return modes


def factor(mat):
    L = []
    for i,row in enumerate(mat):
        z = forward(L, row[:i])
        L.append(z + [(row[i] - sum(q*q for q in z)).sqrt()])
    return L


def oblique_integrals(grid, modes, descriptor):
    wx, wy, bias = map(decimal, descriptor)
    cross = [D(0)]*len(modes)
    forcing = D(0)
    norm = D(0)
    ordinates, weights_y = grid.grids[2]
    y_axis = [grid.values(2, fy) for _,fy in modes]
    for side in (0, 1):
        abscissae, weights_x = grid.grids[side]
        a = D(1) if side == 0 else grid.kappa
        x_axis = [grid.values(side, fx) for fx,_ in modes]
        for i, (x, qx) in enumerate(zip(abscissae, weights_x)):
            bx = x*(1-x)
            for j, (y, qy) in enumerate(zip(ordinates, weights_y)):
                by = y*(1-y)
                e = (2*(wx*x + wy*y + bias)).exp()
                h = (e-1)/(e+1)
                dh = 1-h*h
                dx = (1-2*x)*by*h + bx*by*wx*dh
                dy = bx*(1-2*y)*h + bx*by*wy*dh
                w = qx*qy
                f = 2*y if grid.load == 'linear_y' or (grid.load == 'split_y' and side == 1) else D(1)
                forcing += w*f*bx*by*h
                norm += w*a*(dx*dx+dy*dy)
                for n, ((vx, gx), (vy, gy)) in enumerate(zip(x_axis,y_axis)):
                    cross[n] += w*a*(dx*gx[i]*vy[j]+dy*vx[i]*gy[j])
    return cross, norm, forcing


def fit_dense(base, cells=16):
    with localcontext() as ctx:
        ctx.prec = 45
        return fit_grid(base, cells)


def fit_grid(base, cells):
    modes = axis_modes(base)
    grid = RitzGrid(cells, F(base['kappa']), base['load'], F(base['interface']))
    A = [[grid.stiffness(m,n) for n in modes] for m in modes]
    b = [grid.forcing(m) for m in modes]
    L = factor(A)
    pf = forward(L,b)
    base_value = -sum(z*z for z in pf)
    history = []
    best = None
    # The tanh argument varies moderately in both directions on the unit square.
    for wx,wy in ((1,1),(2,1),(1,2),(2,-1)):
        for offset in (F(-1,2), F(1,2)):
            descriptor = F(wx), F(wy), offset-F(wx+wy,2)
            cross, norm, force = oblique_integrals(grid, modes, descriptor)
            column = forward(L,cross)
            conditional_norm = norm - sum(z*z for z in column)
            work = force - sum(u*v for u,v in zip(column,pf))
            gain = work*work / conditional_norm
            history.append(dict(wx=wx, wy=wy, bias=str(descriptor[2]), training_gain=str(gain),
                                base_training_ritz=str(base_value), full_training_ritz=str(base_value-gain)))
            if best is None or gain > best[0]:
                best = gain,descriptor,column,work/conditional_norm
    _, descriptor, column, extra = best
    original = solve_lower_transpose(L,[u-extra*v for u,v in zip(pf,column)])
    units = []
    output_bias = F(0)
    for (x,y), c in zip(modes,original):
        coefficient = quantized(c)
        if x is None and y is None:
            output_bias += coefficient
        else:
            slope,bias = x or y
            units.append(dict(wx=str(slope if x else 0),wy=str(slope if y else 0),
                              bias=str(bias),coefficient=str(coefficient)))
    wx,wy,bias = descriptor
    units.append(dict(wx=str(wx), wy=str(wy), bias=str(bias), coefficient=str(quantized(extra))))
    return dict(schema=1,architecture='dense_tanh',load=base['load'],kappa=base['kappa'],
                interface=base['interface'],bias=str(output_bias),units=units), history


def csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='retrain and compare stored files without writing')
    args = parser.parse_args()
    base = json.loads((HERE/'phase5_weights_centered.json').read_text(encoding='utf-8'))
    net, rows = fit_dense(base)
    for name,content in (("phase5_weights_dense.json",json.dumps(net,indent=2)+'\n'),
                         ("phase5_train_dense.csv",csv_text(rows))):
        path=HERE/name
        if args.check:
            if content != path.read_text(encoding='utf-8'):
                raise ValueError(f'Retrained output differs from {name}')
        else:
            path.write_text(content,encoding='utf-8',newline='\n')
    print('checked' if args.check else 'frozen', 'dense network; final learned oblique unit', net['units'][-1])
