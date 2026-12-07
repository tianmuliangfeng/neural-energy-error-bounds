"""Compare equally sized flux spaces on the manufactured 2-D benchmark.

Run benchmark_2d.py first. Norms, projections, and checks use exact rationals.
The projection takes only a, the load primitive, and the stream-function basis.
The reference gradient is used only in the independent audit after each solve.
"""

import csv
from dataclasses import dataclass
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

from benchmark_2d import HALF, Problem, X_RULE


@dataclass(frozen=True)
class Mode:
    """Stream x^i y^j, or the interface enrichment (x-anchor)_+ (2y-1)."""

    i: int = 0
    j: int = 0
    anchor: F | None = None

    def curl(self, x, y, cell_midpoint):
        if self.anchor is not None:
            if cell_midpoint < self.anchor:
                return F(0), F(0)
            return 2 * (x - self.anchor), 1 - 2 * y
        dy = self.j * y**(self.j - 1) if self.j else F(0)
        dx = self.i * x**(self.i - 1) if self.i else F(0)
        return x**self.i * dy, -dx * y**self.j


def spaces():
    modes = []
    levels = {"raw": []}
    for p in (1, 2, 3):
        modes.extend(Mode(i, j) for i in range(p + 1) for j in range(p + 1)
                     if max(i, j) == p)
        levels[f"Q{p}"] = list(range(len(modes)))
    for label, location in (("quarter", F(1, 4)), ("interface", HALF)):
        levels[f"Q3+{label}"] = levels["Q3"] + [len(modes)]
        modes.append(Mode(anchor=location))
    return modes, levels


def integration_nodes():
    # Both enrichment positions and the material interface are element edges.
    # Each product has degree at most 6 in either variable; X_RULE is exact to 7.
    cuts = (F(0), F(1, 4), HALF, F(1))
    for left, right in zip(cuts, cuts[1:]):
        midpoint = (left + right) / 2
        for t, wx in X_RULE:
            for y, wy in X_RULE:
                yield left + (right - left) * t, y, midpoint, (right - left) * wx * wy


def assemble(problem, modes, nodes):
    size = len(modes)
    gram = [[F(0) for _ in modes] for _ in modes]
    rhs = [F(0) for _ in modes]
    for x, y, mid, weight, curls in nodes:
        a, _ = problem.side(mid)
        weight /= a
        tau = problem.lifted_flux_x(x, y)
        for i, (dx, dy) in enumerate(curls):
            wx, wy = weight * dx, weight * dy
            rhs[i] -= wx * tau
            for j in range(i + 1):
                ex, ey = curls[j]
                gram[i][j] += wx * ex + wy * ey
    for i in range(size):
        for j in range(i):
            gram[j][i] = gram[i][j]
    return gram, rhs


def projection(gram, rhs, indices):
    # Independent curls give an SPD Gram matrix, so leading pivots are positive.
    matrix = [[gram[i][j] for j in indices] + [rhs[i]] for i in indices]
    n = len(matrix)
    for k in range(n):
        assert matrix[k][k] > 0
        for i in range(k + 1, n):
            factor = matrix[i][k] / matrix[k][k]
            if factor:
                for j in range(k + 1, n + 1):
                    matrix[i][j] -= factor * matrix[k][j]
    coeff = [F(0)] * n
    for i in reversed(range(n)):
        tail = sum(matrix[i][j] * coeff[j] for j in range(i + 1, n))
        coeff[i] = (matrix[i][n] - tail) / matrix[i][i]
    for i in indices:
        assert sum(gram[i][j] * z for j, z in zip(indices, coeff)) == rhs[i]
    gain = sum((rhs[i] * z for i, z in zip(indices, coeff)), F(0))
    return coeff, gain


def audit_flux_gap(problem, nodes, indices, coeff):
    gap = F(0)
    for x, y, mid, weight, curls in nodes:
        a, offset = problem.side(mid)
        _, ux, uy = problem.trial_base(x, y, a, offset)
        qx = problem.lifted_flux_x(x, y) + sum(curls[i][0] * z for i, z in zip(indices, coeff))
        qy = sum(curls[i][1] * z for i, z in zip(indices, coeff))
        gap += weight * ((qx - a * ux)**2 + (qy - a * uy)**2) / a
    return gap


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "benchmark_2d.csv").open(encoding="utf-8", newline="") as stream:
        base_rows = list(csv.DictReader(stream))
    modes, levels = spaces()
    nodes = [(x, y, mid, w, [m.curl(x, y, mid) for m in modes])
             for x, y, mid, w in integration_nodes()]
    rows = []
    for contrast in sorted({F(row["a_right"]) for row in base_rows}):
        problem = Problem(contrast)
        gram, rhs = assemble(problem, modes, nodes)
        audited = {}
        for level, indices in levels.items():
            coeff, gain = projection(gram, rhs, indices)
            gap = audit_flux_gap(problem, nodes, indices, coeff)
            audited[level] = gap
            # Trace bound (5) for spaces whose tangential flux stays continuous.
            # The true tangential flux has jump D*(1-2y), with squared norm D²/3.
            floor = ""
            if level != "Q3+interface":
                left_width = F(1, 4) if level == "Q3+quarter" else HALF
                floor = left_width * HALF * problem.offset**2 / (27 * (contrast * left_width + HALF))
                assert gap >= floor
            for row in base_rows:
                if F(row["a_right"]) != contrast:
                    continue
                # The usable estimate is computed from the raw certificate and
                # the Gram solve. Neither the true error nor the flux audit enters it.
                eta_sq = F(row["certificate_sq"]) - gain
                error_sq = F(row["true_energy_sq"])
                assert eta_sq == error_sq + gap
                ratio = sqrt(float(eta_sq / error_sq)) if error_sq else ""
                rows.append((contrast, row["case"], level, len(indices), gain, eta_sq,
                             gap, floor, error_sq, sqrt(float(eta_sq)), ratio))
        assert audited["raw"] >= audited["Q1"] >= audited["Q2"] >= audited["Q3"]
        assert audited["Q3"] >= audited["Q3+quarter"] >= audited["Q3+interface"] == 0
        assert (audited["Q3+quarter"] > 0) == (contrast != 1)
    path = directory / "projection_2d.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(("a_right", "case", "space", "flux_dofs", "gain_sq", "certificate_sq",
                      "flux_gap_sq", "trace_lower_bound_sq", "true_energy_sq", "certificate", "effectivity"))
        out.writerows(rows)
    print(f"{len(rows)} projected certificates verified; wrote {path.name}")


if __name__ == "__main__":
    main()
