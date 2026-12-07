"""Ordinary fixed Gauss-Legendre quadrature, run after the rigorous decisions.

This diagnostic substitutes an unverified quadrature value for F(v) while
retaining exactly the same rational PDE compliance bounds as the certificate.
Its numerical pass/fail label has no error guarantee.
"""

import argparse
import csv
import json
from copy import deepcopy
from fractions import Fraction as F
from math import cos, fsum, pi, sqrt, tanh
from pathlib import Path

from phase5_data import case_from_json, read_network, validate_network


HERE = Path(__file__).resolve().parent
ORDERS = (8, 16, 32, 64, 128)


def spike_network(base):
    """Add opposite steep tanh units to the trained centered network."""
    net = deepcopy(base)
    w, amplitude = F(1024), F(1,64)
    for center, sign in ((F(1,4)-F(1,512), 1), (F(1,4)+F(1,512), -1)):
        degree = len(net['x_features'])
        net['x_features'].append(dict(weight=str(w), bias=str(-w*center)))
        net['terms'].append(dict(ix=degree, iy=net['y_features'].index(None),
                                 coefficient=str(sign*amplitude)))
    return net


def legendre_value_and_derivative(order, z):
    previous, current = 1.0, z
    for degree in range(2, order+1):
        previous, current = current, ((2*degree-1)*z*current-(degree-1)*previous)/degree
    return current, order*(previous-z*current)/(1-z*z)


def gauss_legendre(order):
    if type(order) is not int or order < 1:
        raise ValueError('A positive integer Gauss order is required')
    nodes = [None]*order
    for i in range((order+1)//2):
        z = cos(pi*(i+0.75)/(order+0.5))
        for _ in range(32):
            p, dp = legendre_value_and_derivative(order,z)
            new_z = z-p/dp
            if abs(new_z-z) <= 2e-16:
                z = new_z
                break
            z = new_z
        else:
            raise ArithmeticError('Unable to locate a Legendre root')
        _, dp = legendre_value_and_derivative(order,z)
        weight = 2/((1-z*z)*dp*dp)
        nodes[i],nodes[order-1-i] = (-z,weight),(z,weight)
    return nodes


def prepare_network(network):
    validate_network(network)
    num = lambda x: float(F(x))
    if network['architecture'] == 'dense_tanh':
        units = [(num(t['wx']),num(t['wy']),num(t['bias']),num(t.get('abs_weight',0)),num(t['coefficient']))
                 for t in network['units']]
        constant = num(network['bias'])
        def layer(x,y,interface):
            h, hx, hy = [], [], []
            sign = -1 if x < interface else 1
            for wx,wy,b,wa,c in units:
                q = tanh(wx*x+wy*y+b+wa*abs(x-interface))
                dq = c*(1-q*q)
                h.append(c*q)
                hx.append((wx+wa*sign)*dq)
                hy.append(wy*dq)
            return fsum([constant]+h), fsum(hx), fsum(hy)
        return layer
    def feature(row):
        return None if row is None else (num(row['weight']),num(row['bias']),num(row.get('abs_weight',0)))
    x_features = [feature(t) for t in network['x_features']]
    y_features = [feature(t) for t in network['y_features']]
    terms = [(t['ix'],t['iy'],num(t['coefficient'])) for t in network['terms']]
    def axis_value(item,z,interface):
        if item is None:
            return 1.0,0.0
        w,b,wa = item
        q = tanh(w*z+b+wa*abs(z-interface))
        return q, (w + (-wa if z < interface else wa))*(1-q*q)
    def layer(x,y,interface):
        xs = [axis_value(t,x,interface) for t in x_features]
        ys = [axis_value(t,y,0) for t in y_features]
        h = fsum(c*xs[i][0]*ys[j][0] for i,j,c in terms)
        hx = fsum(c*xs[i][1]*ys[j][0] for i,j,c in terms)
        hy = fsum(c*xs[i][0]*ys[j][1] for i,j,c in terms)
        return h,hx,hy
    return layer


def polynomial(coefficients,t):
    value = 0.0
    for c in reversed(coefficients):
        value = value*t+c
    return value


def fixed_energy(case, network, order=16):
    """Return a binary64, unverified F(v), one tensor product rule per material."""
    rule = gauss_legendre(order)
    layer = prepare_network(network)
    interface = float(case.interface)
    contributions = []
    for left,right,a,side in ((0,interface,1,'left'),(interface,1,float(case.kappa),'right')):
        load = [([float(c) for c in getattr(mode,side)], [float(c) for c in mode.y]) for mode in case.loads]
        halfwidth = (right-left)/2
        for zx,wx in rule:
            t = (1+zx)/2
            x = left+(right-left)*t
            bx = x*(1-x)
            for zy,wy in rule:
                y = (1+zy)/2
                by = y*(1-y)
                h,hx,hy = layer(x,y,interface)
                v = bx*by*h
                vx = (1-2*x)*by*h + bx*by*hx
                vy = bx*(1-2*y)*h + bx*by*hy
                f = fsum(polynomial(px,t)*polynomial(py,y) for px,py in load)
                contributions.append(wx*wy*halfwidth/2*(a*(vx*vx+vy*vy)-2*f*v))
    return fsum(contributions)


def run_comparison(decisions=None, output_path=None):
    """Optionally accept a mapping {'centered': record,'spike': record} from certify.

    If no mapping is supplied, rigorously decide both fields before computing
    the first ordinary quadrature estimate. Each estimate uses its saved C bounds.
    """
    from phase5_certify import certify_file
    paths = {name:HERE/f'phase5_weights_{name}.json' for name in ('centered','spike')}
    if decisions is None:
        decisions = {name:certify_file(path,degree=6,max_panels=224 if name=='spike' else 1024)
                     for name,path in paths.items()}
    rows = []
    for name,path in paths.items():
        cert = decisions[name]
        if int(cert['degree']) != 6:
            raise ValueError('Use the same degree-6 compliance enclosure as the registered experiment')
        case, network = case_from_json(path), read_network(path)
        for order in ORDERS:
            approx = fixed_energy(case,network,order)
            low = max(F(0),F(cert['C_lower'])+F.from_float(approx))
            high = F(cert['C_upper'])+F.from_float(approx)
            tol = F(cert['tolerance'])
            passed = low <= high <= tol*tol and high <= 4*low
            nominal = 'apparent_pass' if passed else 'apparent_above' if low > tol*tol else 'inconclusive'
            rows.append(dict(network=name,order=order,evaluations=2*order**2,fixed_F=approx,
                             apparent_D=sqrt(low),apparent_U=sqrt(high) if high>=0 else '',
                             fixed_decision=nominal,rigorous_decision=cert['decision'],
                             rigorous_D=cert['D'],rigorous_U=cert['U'],
                             fixed_inside_rigorous_F=F(cert['F_lower'])<=F.from_float(approx)<=F(cert['F_upper'])))
    with Path(output_path or HERE/'phase5_fixed.csv').open('w',encoding='utf-8',newline='') as stream:
        out = csv.DictWriter(stream,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-spike',action='store_true',help='generate the prescribed stress field only')
    args = parser.parse_args()
    if args.freeze_spike:
        base = json.loads((HERE/'phase5_weights_centered.json').read_text(encoding='utf-8'))
        (HERE/'phase5_weights_spike.json').write_text(json.dumps(spike_network(base),indent=2)+'\n',
                                                      encoding='utf-8',newline='\r\n')
    else:
        for row in run_comparison():
            print(row['network'],row['order'],row['fixed_decision'],row['rigorous_decision'])
