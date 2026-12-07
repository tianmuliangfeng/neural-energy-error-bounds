"""Exact 2-D interface benchmark for an equilibrated energy-error certificate.

Run with Python 3.10+ (standard library): python benchmark_2d.py
All integrals, sample checks, and assertions use fractions. Square roots in
the CSV are provided for readability alongside their exact squared norms.
"""

import csv
from dataclasses import dataclass
from fractions import Fraction as F
from math import sqrt
from pathlib import Path


HALF = F(1, 2)
# Closed Newton–Cotes weights, normalized to integrate over the unit interval.
# The degrees of exactness are 7 and 5 respectively. Both rules are positive.
X_RULE = tuple((F(i, 6), F(w, 840)) for i, w in enumerate((41, 216, 27, 272, 27, 216, 41)))
Y_RULE = tuple((F(i, 4), F(w, 90)) for i, w in enumerate((7, 32, 12, 32, 7)))


@dataclass(frozen=True)
class Problem:
    """Vertical interface x=1/2, homogeneous Dirichlet data on the square."""

    contrast: F

    @property
    def c(self):
        return (self.contrast + 3) / (2 * (self.contrast + 1))

    @property
    def offset(self):
        return (self.contrast - 1) * (self.c / 2 - F(1, 4))

    def side(self, x):
        return (F(1), F(0)) if x < HALF else (self.contrast, self.offset)

    def load(self, x, y, offset):
        return 2 * (y * (1 - y) + self.c * x - x * x + offset)

    def trial_base(self, x, y, coefficient, offset):
        """Manufactured base field and its gradient on one material side."""
        shape_x = (self.c * x - x * x + offset) / coefficient
        shape_y = y * (1 - y)
        return (shape_x * shape_y, (self.c - 2 * x) * shape_y / coefficient,
                shape_x * (1 - 2 * y))

    def lifted_flux_x(self, x, y):
        """The right-hand-side primitive -integral_0^x f(t,y) dt; flux_y=0."""
        return (-2 * x * y * (1 - y) - self.c * x * x + F(2, 3) * x**3
                - 2 * self.offset * max(F(0), x - HALF))


@dataclass(frozen=True)
class Hat:
    """Tensor-product Q1 spline enrichment supported on a square."""

    center_x: F
    radius: F
    height: F
    center_y: F = F(7, 16)

    def cuts(self, center):
        return (center - self.radius, center, center + self.radius)

    def line(self, x, center, interior_point):
        """One-sided value and slope, selected by the integration cell."""
        if abs(interior_point - center) >= self.radius:
            return F(0), F(0)
        slope = (1 if interior_point < center else -1) / self.radius
        return 1 + slope * (x - center), slope


def verify_samples(problem, hat):
    """Check the field/gradient on 81 nodes and the strong PDE on 42 nodes."""
    strong_samples = 0
    for i in range(9):
        x = F(i, 8)
        a, offset = problem.side(x)
        hx, dhx = hat.line(x, hat.center_x, x)
        for j in range(9):
            y = F(j, 8)
            hy, dhy = hat.line(y, hat.center_y, y)
            assert (hx * hy, dhx * hy, hx * dhy) == (0, 0, 0)
            base_value = problem.trial_base(x, y, a, offset)[0]
            if i in (0, 8) or j in (0, 8):
                assert base_value + hat.height * hx * hy == 0
            elif x != HALF:
                # Away from hat edges its pure second derivatives vanish.
                base_xx = -2 * y * (1 - y) / a
                base_yy = -2 * (problem.c * x - x*x + offset) / a
                assert a * (base_xx + base_yy) + problem.load(x, y, offset) == 0
                strong_samples += 1
    assert strong_samples == 42
    return strong_samples


def verify_flux_lifting(problem):
    """Check the primitive against direct integration of the independent load.

    Per material the primitive has degrees at most (3,2), so agreement on four
    distinct x coordinates and three y coordinates proves polynomial equality.
    """
    for i in range(7):
        x = F(i, 6)
        edges = sorted({F(0), min(HALF, x), x})
        for y in (F(0), HALF, F(1)):
            integral = F(0)
            for start, stop in zip(edges, edges[1:]):
                _, offset = problem.side((start + stop) / 2)
                integral += (stop - start) * sum(
                    weight * problem.load(start + node * (stop - start), y, offset)
                    for node, weight in X_RULE)
            assert problem.lifted_flux_x(x, y) == -integral


def integrate_errors(problem, hat):
    """Directly integrate the certificate, true energy error, and flux error.

    Interior points select the polynomial pieces; all endpoint evaluations use
    their corresponding one-sided traces. The largest bidegree is (6,4).
    """
    x_cuts = sorted({F(0), F(1), HALF, *hat.cuts(hat.center_x)})
    y_cuts = sorted({F(0), F(1), *hat.cuts(hat.center_y)})
    certificate_sq = true_sq = flux_gap_sq = F(0)
    for x0, x1 in zip(x_cuts, x_cuts[1:]):
        xmid = (x0 + x1) / 2
        a, offset = problem.side(xmid)
        for y0, y1 in zip(y_cuts, y_cuts[1:]):
            ymid = (y0 + y1) / 2
            area = (x1 - x0) * (y1 - y0)
            for tx, wx in X_RULE:
                x = x0 + tx * (x1 - x0)
                hx, dhx = hat.line(x, hat.center_x, xmid)
                for ty, wy in Y_RULE:
                    y = y0 + ty * (y1 - y0)
                    hy, dhy = hat.line(y, hat.center_y, ymid)
                    _, ux, uy = problem.trial_base(x, y, a, offset)
                    vx = ux + hat.height * dhx * hy
                    vy = uy + hat.height * hx * dhy
                    flux_x = problem.lifted_flux_x(x, y)
                    weight = area * wx * wy
                    certificate_sq += weight * ((flux_x - a * vx)**2 / a + a * vy**2)
                    true_sq += weight * a * ((ux - vx)**2 + (uy - vy)**2)
                    flux_gap_sq += weight * ((flux_x - a * ux)**2 / a + a * uy**2)
    return certificate_sq, true_sq, flux_gap_sq


def main():
    for rule, degree in ((X_RULE, 7), (Y_RULE, 5)):
        for k in range(degree + 1):
            assert sum(w * t**k for t, w in rule) == F(1, k + 1)
    cases = (
        ('exact_base', Hat(F(5, 16), F(1, 32), F(0))),
        ('left', Hat(F(5, 16), F(1, 32), F(1, 8))),
        ('left_narrow', Hat(F(5, 16), F(1, 64), F(1, 8))),
        ('right', Hat(F(11, 16), F(1, 32), F(1, 8))),
        ('left_small_height', Hat(F(5, 16), F(1, 32), F(1, 64))),
    )
    rows = []
    for contrast in (F(1, 10), F(1), F(10), F(100)):
        problem = Problem(contrast)
        verify_flux_lifting(problem)
        left_u = problem.trial_base(HALF, F(1, 3), F(1), F(0))
        right_u = problem.trial_base(HALF, F(1, 3), contrast, problem.offset)
        assert left_u[0] == right_u[0] and left_u[1] == contrast * right_u[1]
        fixed_gap = None
        for label, hat in cases:
            count = verify_samples(problem, hat)
            certificate, true_error, gap = integrate_errors(problem, hat)
            patch_coefficient, _ = problem.side(hat.center_x)
            assert true_error == F(8, 3) * patch_coefficient * hat.height**2
            assert gap > 0 and certificate == true_error + gap
            assert fixed_gap is None or fixed_gap == gap
            fixed_gap = gap
            ratio = sqrt(float(certificate / true_error)) if true_error else ''
            rows.append((contrast, label, hat.center_x, hat.center_y, hat.radius, hat.height,
                         81, count, 0, true_error, gap, certificate, sqrt(float(true_error)),
                         sqrt(float(certificate)), ratio))
    path = Path(__file__).with_name('benchmark_2d.csv')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('a_right', 'case', 'center_x', 'center_y', 'radius', 'height',
                         'field_gradient_sample_count', 'strong_interior_sample_count',
                         'sampled_strong_loss', 'true_energy_sq', 'flux_gap_sq', 'certificate_sq',
                         'true_energy', 'certificate', 'effectivity'))
        writer.writerows(rows)
    print(f'{len(rows)} exact certificates verified; wrote {path.name}')


if __name__ == '__main__':
    main()
