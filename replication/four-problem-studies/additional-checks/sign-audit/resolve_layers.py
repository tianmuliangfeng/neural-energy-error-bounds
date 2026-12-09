"""Integrate physical-coordinate fields on horizontal lines split at tanh transitions."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import zipfile

import numpy as np
from numpy.polynomial.legendre import leggauss

from check_signs import HERE, Q, axis, read_inputs, write_csv


@lru_cache(None)
def rule(order):
    return leggauss(order)


def clipped(points, lo, hi):
    return np.unique(np.clip(np.concatenate(points), lo, hi))


def split_line(field, y, lo, hi, divisions):
    """Locate sign changes of second-layer preactivations in the first-layer mesh."""
    w = field.W1[:, 0]
    off = y*field.W1[:, 1] + field.b1
    mask = w != 0
    c = -off[mask] / w[mask]
    offsets = np.linspace(-20, 20, 2*divisions + 1)
    points = clipped([np.linspace(lo, hi, divisions+1),
                      (c + offsets[:,None]/np.abs(w[mask])).ravel()], lo, hi)
    soft = np.tanh(points[:,None]*w + off)
    gate = soft @ field.W2.T + field.b2
    i, j = np.nonzero((gate[:-1] < 0) != (gate[1:] < 0))
    if len(i) == 0:
        return points
    left, right = points[i], points[i+1]
    sign = gate[i,j] < 0
    weights = field.W2[j]
    for _ in range(40):
        mid = (left + right)/2
        v = np.sum(weights * np.tanh(mid[:,None]*w + off), axis=1) + field.b2[j]
        same = (v < 0) == sign
        left, right = np.where(same, mid, left), np.where(same, right, mid)
    roots = (left + right)/2
    h = np.tanh(roots[:,None]*w + off)
    slope = np.abs(np.sum(weights*(1-h*h)*w, axis=1))
    offsets = np.array([-32.,-16.,-8.,-4.,-2.,-1.,0.,1.,2.,4.,8.,16.,32.])
    return clipped([points, (roots + offsets[:,None]/np.maximum(slope, 1.)).ravel()], lo, hi)


def section(field, y, order, divisions):
    nodes, weights = rule(order)
    energy = work = 0.
    peak = (0., 0.)
    for right, (lo, hi, a) in enumerate(((0.,field.alpha,1.),(field.alpha,1.,field.kappa))):
        edges = split_line(field, y, lo, hi, divisions)
        half = np.diff(edges)[:,None]/2
        x = (edges[:-1,None] + half*(1+nodes)).reshape(-1,1)
        w = (half*weights).ravel()
        g, load = field.integrands(x, np.full_like(x,y), a, right)
        energy += w @ g
        work += w @ load
        j = np.argmax(g)
        if g[j] > peak[0]:
            peak = (g[j], x[j,0])
    return energy, work, *peak


def split_integral(field, n, order, divisions):
    if field.mapped:
        raise ValueError("Split lines configured for t=x")
    yn, yw = rule(order)
    ys = ((np.arange(n)[:,None] + .5*(1+yn))/n).ravel()
    weights = np.tile(yw/(2*n), n)
    output = np.asarray([section(field, y, order, divisions) for y in ys])
    energy, work = weights @ output[:,:2]
    i = output[:,2].argmax()
    return dict(value=energy-work, gradient_energy=energy, twice_load=work,
                max_sampled_gradient_density=output[i,2], peak_x=output[i,3], peak_y=ys[i])


def midline_peak(field):
    """Width at half the sampled peak on the horizontal line y=1/2."""
    y = .5
    _, _, peak, x_peak = section(field, y, 12, 64)
    right = x_peak > field.alpha
    a = field.kappa if right else 1.
    lo, hi = (field.alpha, 1.) if right else (0., field.alpha)

    def density(x):
        return field.integrands(np.array([[x]]), np.array([[y]]), a, right)[0][0]

    def half_crossing(direction):
        inner = x_peak
        step = 1e-9
        while True:
            outer = inner + direction*step
            if not lo <= outer <= hi:
                raise ValueError("No half-height crossing before the interface/boundary")
            if density(outer) < peak/2:
                break
            inner = outer
            step *= 1.5
        for _ in range(45):
            mid = (inner+outer)/2
            if density(mid) >= peak/2:
                inner = mid
            else:
                outer = mid
        return (inner+outer)/2

    xleft, xright = half_crossing(-1), half_crossing(1)
    x8, _ = axis(np.linspace(lo,hi,9))
    return dict(y=y, sampled_peak_x=x_peak, sampled_peak_density=peak,
                left_half_height=xleft, right_half_height=xright,
                half_height_width=xright-xleft, nearest_coarse_x_distance=np.min(abs(x8-x_peak)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE.parent / "abc-replication.zip")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        models, pairs = read_inputs(archive)
    names = [n for n in models if n.startswith("P3_") or n=="P4_physical_seed3"]
    rows = []
    for n, order, divisions in ((16,8,32),(32,10,48),(64,12,64)):
        for name in names:
            field, lo, hi, _, _ = models[name]
            result = split_integral(field, n, order, divisions)
            row = dict(name=name, panels_y=n, gauss_order=order, initial_x_divisions=divisions,
                       **result, inside=lo<=Q(float(result["value"]))<=hi)
            rows.append(row)
            print(name, n, result["value"], row["inside"], flush=True)
        write_csv(args.output / "split-integrals.csv", rows)
    write_csv(args.output / "midline-peaks.csv",
              [dict(name=n, **midline_peak(models[n][0])) for n in names])
    with (args.output / "integrals.csv").open(encoding="utf-8", newline="") as f:
        values = {r["name"]:float(r["value"]) for r in csv.DictReader(f)
                  if int(r["panels_per_axis"]) == 128}
    values.update({r["name"]:r["value"] for r in rows if r["panels_y"] == 64})
    for name, val in values.items():
        assert models[name][1] <= Q(float(val)) <= models[name][2]
    checks = []
    for p in pairs:
        a, b = p["a"], p["b"]
        winner = a if values[a] < values[b] else b
        assert winner == p["winner"] and values[a] != values[b]
        checks.append(dict(a=a,b=b,strict_winner=winner,estimate_a=values[a],
                           estimate_b=values[b],difference=values[a]-values[b]))
    write_csv(args.output / "resolved-pairs.csv", checks)
    print(f"{len(values)} estimates inside the archived intervals; {len(checks)} signs reproduced.")


if __name__ == "__main__":
    main()
