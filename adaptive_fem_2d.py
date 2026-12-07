"""Certified adaptive Q1 finite elements on a fitted two-material rectangle grid.

Only standard-library modules are needed. The loads are 1, 2*y, and 1 on
the left with 2*y on the right. Each run
starts on a fresh 2-by-2 mesh. Coordinates, returned nodal coefficients and
certificate integrals are rational; an inexpensive floating-point PCG iteration
only proposes the coefficients. The estimator needs neither an exact linear
solve nor the PDE solution. Run this file to regenerate adaptive_fem_2d.csv.
"""

import argparse
import csv
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from time import perf_counter


# (slope, intercept) of f on the left and right rectangles.
LOADS = {"constant": ((0, 1), (0, 1)), "linear_y": ((2, 0), (2, 0)),
         "split_y": ((0, 1), (2, 0))}
TOLERANCES = (F(3, 100), F(3, 200))
CONTRASTS = (F(1, 10), F(1), F(10), F(100))
SIGNS = ((-1, -1), (1, -1), (-1, 1), (1, 1))
QUANTUM = 1 << 44


@dataclass(frozen=True)
class Grid:
    xs: tuple
    ys: tuple
    interface: F = F(1, 2)

    def __post_init__(self):
        if self.interface not in self.xs or not 0 < self.interface < 1:
            raise ValueError("The interior material interface must be a mesh line")

    def cells(self):
        stride = len(self.xs)
        for j, (y0, y1) in enumerate(zip(self.ys, self.ys[1:])):
            for i, (x0, x1) in enumerate(zip(self.xs, self.xs[1:])):
                n = j * stride + i
                yield i, j, (n, n+1, n+stride, n+stride+1), x0, x1, y0, y1

    def free_nodes(self, dual):
        nx, ny = len(self.xs), len(self.ys)
        if dual:
            # Fix the arbitrary additive constant of the stream function.
            return list(range(1, nx * ny))
        return [j*nx+i for j in range(1, ny-1) for i in range(1, nx-1)]


def local_stiffness(hx, hy):
    return [[sx*tx*(hy/hx)*(1/3 if sy == ty else 1/6)
             + sy*ty*(hx/hy)*(1/3 if sx == tx else 1/6)
             for tx, ty in SIGNS] for sx, sy in SIGNS]


def load_piece(load, right, interface=F(1, 2)):
    # The known continuous x-primitive of f is x*f + shift(y).
    (ml, bl), (mr, br) = LOADS[load]
    if right:
        return mr, br, interface*(ml-mr), interface*(bl-br)
    return ml, bl, F(0), F(0)


def assemble(grid, kappa, load, dual):
    free = grid.free_nodes(dual)
    index = {node: i for i, node in enumerate(free)}
    rhs = [0.0] * len(free)
    rows = [{} for _ in free]
    pieces = ([tuple(map(float, load_piece(load, right, grid.interface))) for right in (False, True)]
              if isinstance(load, str) else None)
    templates = {}
    for _, _, ids, x0, x1, y0, y1 in grid.cells():
        hx, hy = float(x1-x0), float(y1-y0)
        xc, yc = float((x1+x0)/2), float((y1+y0)/2)
        right = x1 > grid.interface
        a = float(kappa) if right else 1.0
        weight = 1/a if dual else a
        if (hx, hy) not in templates:
            templates[hx, hy] = local_stiffness(hx, hy)
        stiffness = templates[hx, hy]
        if pieces is None:
            f0, fs, ft, fst, p0, ps, _, _ = map(float, load.cell_moments(x0,x1,y0,y1,right))
        else:
            slope, intercept, shift_m, shift_b = pieces[right]
            fmid = slope * yc + intercept
        for k, node in enumerate(ids):
            if node not in index:
                continue
            i = index[node]
            sx, sy = SIGNS[k]
            if pieces is None:
                # Cell averages against s=(x-xc)/hx,t=(y-yc)/hy; P is the
                # continuous horizontal primitive of f, so sigma_x=-P+psi_y.
                value = (hx*sy*(p0/2+sx*ps)/a if dual else
                         hx*hy*(f0/4+sx*fs/2+sy*ft/2+sx*sy*fst))
                rhs[i] += value
            elif dual:
                # -int tau.curl(phi)/a, with tau_x=-(x*f(y)+shift(y)).
                rhs[i] += hx * sy * ((xc*fmid + shift_m*yc + shift_b)/2
                                      + sx*hx*fmid/12) / a
            else:
                rhs[i] += hx * hy * (fmid/4 + sy*slope*hy/24)
            for l, neighbor in enumerate(ids):
                if neighbor in index:
                    j = index[neighbor]
                    rows[i][j] = rows[i].get(j, 0.0) + weight * stiffness[k][l]
    return free, rows, rhs


def solve(grid, kappa, load, dual, initial):
    free, rows, rhs = assemble(grid, kappa, load, dual)
    inv_diag = [1/row[i] for i, row in enumerate(rows)]
    matrix = [list(row.items()) for row in rows]

    def apply(vec):
        return [sum(a * vec[j] for j, a in row) for row in matrix]

    n = len(free)
    x = [float(initial[node]) for node in free] if initial is not None else [0.0] * n
    r = [a - b for a, b in zip(rhs, apply(x))]
    z = [d * v for d, v in zip(inv_diag, r)]
    direction = z.copy()
    rz = sum(v*w for v, w in zip(r, z))
    target = 1e-22 * sum(d*v*v for d, v in zip(inv_diag, rhs))
    iterations = 0
    while rz > target:
        ad = apply(direction)
        step = rz / sum(v*w for v, w in zip(direction, ad))
        x = [v + step*w for v, w in zip(x, direction)]
        r = [v - step*w for v, w in zip(r, ad)]
        z = [d * v for d, v in zip(inv_diag, r)]
        next_rz = sum(v*w for v, w in zip(r, z))
        beta = next_rz / rz
        direction = [v + beta*w for v, w in zip(z, direction)]
        rz = next_rz
        iterations += 1
        if iterations > 3*n + 30:
            raise ArithmeticError("PCG failed to reach the proposal tolerance")
    field = [F(0)] * (len(grid.xs)*len(grid.ys))
    for node, value in zip(free, x):
        field[node] = F(round(value * QUANTUM), QUANTUM)
    return field, iterations


def slopes(values, ids, hx, hy):
    v00, v10, v01, v11 = (values[i] for i in ids)
    return ((v10-v00+v11-v01)/(2*hx), (v01-v00+v11-v10)/(2*hy),
            v00-v10-v01+v11, (v00+v10+v01+v11)/4)


def audit(grid, kappa, load, v, psi):
    """Integrate true primal/dual gap using centered tensor-product moments.

    Write s=(x-xc)/hx and t=(y-yc)/hy. The normalized squared L2 norm
    of A+B*s+C*t+D*s*t is A²+(B²+C²)/12+D²/144. The Q1 derivatives,
    the proposed flux and the weighted flux discrepancy all have this form.
    """
    pieces = ([load_piece(load, right, grid.interface) for right in (False, True)]
              if isinstance(load, str) else None)
    local = []
    primal_score = dual_energy = F(0)
    for i, j, ids, x0, x1, y0, y1 in grid.cells():
        hx, hy = x1-x0, y1-y0
        area = hx * hy
        xc, yc = (x1+x0)/2, (y1+y0)/2
        right = x1 > grid.interface
        a = kappa if right else F(1)
        vx, vy, twist_v, vm = slopes(v, ids, hx, hy)
        px, py, twist_p, _ = slopes(psi, ids, hx, hy)
        if pieces is None:
            f0, fs, ft, fst, p0, ps, pt, p2 = load.cell_moments(x0,x1,y0,y1,right)
            load_v = f0*vm+fs*hx*vx+ft*hy*vy+fst*twist_v
            sx, ty = twist_p/hy, -twist_p/hx
            flux_norm = py**2+px**2+(sx**2+ty**2)/12+p2-2*(py*p0+sx*ps)
            rx, ry = py-a*vx, -px-a*vy
            xt, ys = -a*twist_v/hx, -a*twist_v/hy
            discrepancy = rx**2+ry**2+(sx**2+xt**2+ys**2+ty**2)/12+p2-2*(rx*p0+sx*ps+xt*pt)
        else:
            slope, intercept, shift_m, shift_b = pieces[right]
            b = slope * yc + intercept
            # sigma_x = A+B*s+C*t+D*s*t, sigma_y = -px - t*twist_p/hx.
            qa = py-xc*b-shift_m*yc-shift_b
            qb = twist_p/hy-hx*b
            qc = -(xc*slope+shift_m)*hy
            qd = -hx*slope*hy
            flux_norm = qa**2 + px**2 + (qb**2+qc**2+(twist_p/hx)**2)/12 + qd**2/144
            discrepancy = ((qa-a*vx)**2 + (-px-a*vy)**2
                           + (qb**2 + (qc-a*twist_v/hx)**2
                              + (a*twist_v/hy)**2 + (twist_p/hx)**2)/12 + qd**2/144)
            load_v = b*vm + slope*hy*hy*vy/12
        dual_energy += area/a * flux_norm
        local.append((area/a * discrepancy, i, j))
        norm_v = vx**2 + vy**2 + ((twist_v/hx)**2+(twist_v/hy)**2)/12
        primal_score += area * (2*load_v - a*norm_v)
    eta_sq = sum(v for v, _, _ in local)
    assert eta_sq == dual_energy - primal_score
    return eta_sq, primal_score, dual_energy, local


def marked_grid(grid, local, total):
    """Dörfler marking at 1/2; bisect longest edges and close tensor lines."""
    new_x, new_y = set(grid.xs), set(grid.ys)
    captured = F(0)
    # Stable geometric tie break for rational indicators.
    for count, (value, i, j) in enumerate(sorted(local, key=lambda e: (-e[0], e[2], e[1])), 1):
        hx = grid.xs[i+1] - grid.xs[i]
        hy = grid.ys[j+1] - grid.ys[j]
        if hx >= hy:
            new_x.add((grid.xs[i]+grid.xs[i+1])/2)
        if hy >= hx:
            new_y.add((grid.ys[j]+grid.ys[j+1])/2)
        captured += value
        if 2*captured >= total:
            break
    return Grid(tuple(sorted(new_x)), tuple(sorted(new_y)), grid.interface), count


def prolong(source, target, v):
    def locations(old, new):
        indices = [min(bisect_right(old, x)-1, len(old)-2) for x in new]
        return [(i, (x-old[i])/(old[i+1]-old[i])) for x, i in zip(new, indices)]
    xloc, yloc = locations(source.xs, target.xs), locations(source.ys, target.ys)
    result = []
    nx = len(source.xs)
    for j, t in yloc:
        for i, s in xloc:
            n = j*nx+i
            lo = (1-s)*v[n] + s*v[n+1]
            hi = (1-s)*v[n+nx] + s*v[n+nx+1]
            result.append((1-t)*lo + t*hi)
    return result


def adaptive_path(interface, kappa, target_sq, load, max_cells=None, max_steps=None):
    """Yield the actual returned field, stream and exact certificate at each fitted level."""
    start = perf_counter()
    grid = Grid((F(0), interface, F(1)), (F(0), F(1, 2), F(1)), interface)
    v = psi = None
    level = 0
    total_cells = total_iters = 0
    while True:
        v, pv_iter = solve(grid, kappa, load, False, v)
        psi, ps_iter = solve(grid, kappa, load, True, psi)
        eta_sq, primal, dual, local = audit(grid, kappa, load, v, psi)
        nx, ny = len(grid.xs)-1, len(grid.ys)-1
        total_cells += nx*ny
        total_iters += pv_iter + ps_iter
        passed = eta_sq <= target_sq
        next_grid = None
        if not passed and (max_steps is None or level+1 < max_steps):
            next_grid, marked = marked_grid(grid, local, eta_sq)
            if max_cells is not None and (len(next_grid.xs)-1)*(len(next_grid.ys)-1)>max_cells:
                next_grid = None
        else:
            marked = 0
        row = dict(level=level,
                            nx=nx, ny=ny, cells=nx*ny, primal_dofs=(nx-1)*(ny-1),
                            dual_dofs=(nx+1)*(ny+1)-1, marked=marked,
                            pcg_primal_iters=pv_iter, pcg_dual_iters=ps_iter,
                            cumulative_cell_audits=total_cells, cumulative_pcg_iters=total_iters,
                            primal_score=primal, dual_energy=dual, eta_sq=eta_sq,
                            eta=sqrt(float(eta_sq)), passed=int(passed),
                            elapsed_sec=perf_counter()-start)
        yield grid, v, psi, row
        if next_grid is None:
            return
        v = prolong(grid, next_grid, v)
        psi = prolong(grid, next_grid, psi)
        grid = next_grid
        level += 1


def run(kappa, tolerance, load="constant"):
    """Historic centered benchmark. Warm starts are confined to one adaptive solve."""
    kappa, tolerance = F(kappa), F(tolerance)
    if kappa <= 0 or tolerance <= 0 or load not in LOADS:
        raise ValueError("positive rational kappa/tolerance and a supported load required")
    return [dict(load=load,kappa=kappa,tolerance=tolerance,**row)
            for _,_,_,row in adaptive_path(F(1,2),kappa,tolerance**2,load)]


def small_mesh_check():
    """Hand-check one Ritz coefficient and integrate sample gaps by Simpson."""
    cuts = (F(0), F(1, 2), F(1))
    grid = Grid(cuts, cuts)
    v, _ = solve(grid, F(1), "constant", False, None)
    assert v[4] == F(3, 32) and sum(v) == F(3, 32)
    # Prescribe a continuous stream field unrelated to a Galerkin solution.
    psi = [F(i % 5 - i // 3, 7) for i in range(9)]
    rule = ((F(0), F(1, 6)), (F(1, 2), F(2, 3)), (F(1), F(1, 6)))
    for load, ((ml, bl), (mr, br)) in LOADS.items():
        gap = F(0)
        for _, _, ids, x0, x1, y0, y1 in grid.cells():
            hx, hy = x1-x0, y1-y0
            a = 1 if x1 <= F(1, 2) else 10
            for s, w in rule:
                x = x0+hx*s
                for t, z in rule:
                    y = y0+hy*t
                    dx = (-(1-t)/hx, (1-t)/hx, -t/hx, t/hx)
                    dy = (-(1-s)/hy, -s/hy, (1-s)/hy, s/hy)
                    fl, fr = ml*y+bl, mr*y+br
                    tau = -(min(x, F(1, 2))*fl + max(F(0), x-F(1, 2))*fr)
                    rx = tau+sum(psi[n]*ey-a*v[n]*ex for n, ex, ey in zip(ids, dx, dy))
                    ry = sum(-psi[n]*ex-a*v[n]*ey for n, ex, ey in zip(ids, dx, dy))
                    gap += w*z*hx*hy*(rx**2+ry**2)/a
        assert gap == audit(grid, F(10), load, v, psi)[0]


def verify_reference(records, reference_file):
    """Check the already recorded decisions against independent compliance bounds."""
    with reference_file.open(encoding="utf-8", newline="") as stream:
        bounds = {(r["load"], F(r["kappa"])): (F(r["energy_lower"]), F(r["energy_upper"]))
                  for r in csv.DictReader(stream)}
    for row in records:
        lower, upper = bounds[row["load"], F(row["kappa"])]
        primal, dual = F(row["primal_score"]), F(row["dual_energy"])
        assert primal <= lower <= upper <= dual
        assert 0 <= lower-primal <= upper-primal <= F(row["eta_sq"])
        if int(row["passed"]):
            assert upper-primal <= F(row["tolerance"])**2
    print(f"Independent compliance enclosures verified for {len(records)} mesh levels.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kappa", nargs="+", type=F, default=CONTRASTS)
    p.add_argument("--tolerance", nargs="+", type=F, default=TOLERANCES)
    p.add_argument("--load", nargs="+", choices=LOADS, default=list(LOADS))
    p.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".csv"))
    p.add_argument("--audit-existing", type=Path, metavar="REFERENCE_CSV",
                   help="verify already generated --output rows without running adaptation")
    args = p.parse_args()
    small_mesh_check()
    if args.audit_existing:
        with args.output.open(encoding="utf-8", newline="") as stream:
            verify_reference(list(csv.DictReader(stream)), args.audit_existing)
        return
    records = []
    for load in args.load:
        for kappa in args.kappa:
            for tolerance in args.tolerance:
                history = run(kappa, tolerance, load)
                last = history[-1]
                print(f"{load:9s} k={str(kappa):>4s} tol={float(tolerance):.3f} "
                      f"cells={last['cells']:5d} eta={last['eta']:.7f} "
                      f"{last['elapsed_sec']:.3f}s", flush=True)
                records.extend(history)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
