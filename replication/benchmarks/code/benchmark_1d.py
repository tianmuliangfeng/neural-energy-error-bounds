"""Certified energy errors on a rod with two materials. Python standard library."""

import csv
from dataclasses import dataclass
from fractions import Fraction as Q
from math import sqrt
from pathlib import Path


ZERO, MID, ONE = Q(0), Q(1, 2), Q(1)
SAMPLES = tuple(Q(i, 16) for i in range(1, 16, 2))


@dataclass(frozen=True)
class Rod:
    a_left: Q
    a_right: Q
    f_left: Q = Q(1)
    f_right: Q = Q(2)

    def a(self, interior):
        return self.a_left if interior < MID else self.a_right

    def f(self, interior):
        return self.f_left if interior < MID else self.f_right

    def primitive(self, x):
        return self.f_left * min(x, MID) + self.f_right * max(ZERO, x - MID)

    def resistance(self, x):
        return min(x, MID) / self.a_left + max(ZERO, x - MID) / self.a_right

    def resistance_midpoint(self):
        target = self.resistance(ONE) / 2
        if target <= self.resistance(MID):
            return self.a_left * target
        return MID + self.a_right * (target - self.resistance(MID))

    # Independent reference: two loaded Dirichlet subintervals coupled by
    # their interface temperature. Each subinterval contributes a P2 bubble.
    def exact_value(self, x):
        interface_value = (self.f_left + self.f_right) / (8 * (self.a_left + self.a_right))
        if x <= MID:
            return 2*x*interface_value + self.f_left*x*(MID-x)/(2*self.a_left)
        return 2*(ONE-x)*interface_value + self.f_right*(x-MID)*(ONE-x)/(2*self.a_right)

    def exact_slope(self, x, interior):
        interface_value = (self.f_left + self.f_right) / (8 * (self.a_left + self.a_right))
        if interior < MID:
            return 2*interface_value + self.f_left * (Q(1, 4) - x) / self.a_left
        return -2*interface_value + self.f_right * (Q(3, 4) - x) / self.a_right


@dataclass(frozen=True)
class Segment:
    left: Q
    right: Q
    value_left: Q
    slope_left: Q
    second_derivative: Q

    def slope(self, x):
        return self.slope_left + self.second_derivative * (x - self.left)

    def value(self, x):
        dx = x - self.left
        return self.value_left + dx * (self.slope_left + self.second_derivative * dx / 2)


def quadratic_trial(value, breaks=()):
    """Exact interpolation of a continuous function known to be P2 per span."""
    nodes = sorted({ZERO, MID, ONE, *breaks})
    assert value(ZERO) == value(ONE) == 0
    trial = []
    for left, right in zip(nodes, nodes[1:]):
        width = right - left
        mid = (left + right) / 2
        u0, um, u1 = value(left), value(mid), value(right)
        curvature = 4 * (u0 - 2*um + u1) / width**2
        slope = (u1 - u0) / width - curvature * width / 2
        trial.append(Segment(left, right, u0, slope, curvature))
    return trial


def square_integral(left_trace, right_trace, width):
    """Exact integral of the square of an affine function on one interval."""
    return width * (left_trace**2 + left_trace * right_trace + right_trace**2) / 3


def certificate_squared(rod, trial, window_end):
    """Uses the trial, two material/load records and W=[0,window_end]."""
    endpoints = sorted({ZERO, min(window_end, MID), window_end})
    load_moment = Q(0)
    for x0, x1 in zip(endpoints, endpoints[1:]):
        weighted_width = (x1 - x0) / rod.a((x0 + x1) / 2)
        load_moment += weighted_width * (rod.primitive(x0) + rod.primitive(x1)) / 2
    window_piece = next(p for p in trial if p.left <= window_end <= p.right)
    trial_difference = window_piece.value(window_end) - trial[0].value(ZERO)
    flux_constant = (trial_difference + load_moment) / rod.resistance(window_end)
    eta_sq = Q(0)
    for p in trial:
        a = rod.a((p.left + p.right) / 2)
        trace0 = flux_constant - rod.primitive(p.left) - a * p.slope(p.left)
        trace1 = flux_constant - rod.primitive(p.right) - a * p.slope(p.right)
        eta_sq += square_integral(trace0, trace1, p.right - p.left) / a
    return eta_sq


def reference_error_squared(rod, trial):
    total = Q(0)
    for p in trial:
        interior = (p.left + p.right) / 2
        trace0 = rod.exact_slope(p.left, interior) - p.slope(p.left)
        trace1 = rod.exact_slope(p.right, interior) - p.slope(p.right)
        total += rod.a(interior) * square_integral(trace0, trace1, p.right - p.left)
    return total


def sampled_loss(rod, trial):
    """Mean squared strong residual at eight fixed, non-interface points."""
    total = Q(0)
    for x in SAMPLES:
        p = next(p for p in trial if p.left < x < p.right)
        total += (rod.f(x) + rod.a(x) * p.second_derivative)**2
    return total / len(SAMPLES)


def fitted_trials(rod):
    # Minimise the sampled loss over beta*x*(1-x) + gamma*hat(x).
    # All three ReLU breakpoints lie in a gap in the collocation grid.
    beta = (rod.a_left*rod.f_left + rod.a_right*rod.f_right) / (
        2 * (rod.a_left**2 + rod.a_right**2)
    )
    def base(x):
        return beta * x * (ONE - x)

    base_trial = quadratic_trial(base)
    loss = sampled_loss(rod, base_trial)
    baseline_error_sq = reference_error_squared(rod, base_trial)
    yield "fit", "", "", beta, loss, base_trial
    center, height = Q(1, 4), Q(1, 64)
    for width in (Q(1, 32), Q(1, 64), Q(1, 256)):
        def with_hat(x):
            return base(x) + height * max(ZERO, ONE - abs(x - center) / width)

        breaks = (center-width, center, center+width)
        assert all(abs(x-center) > width for x in SAMPLES)
        trial = quadratic_trial(with_hat, breaks)
        assert sampled_loss(rod, trial) == loss
        # The hat's own energy and its cross term follow from its slopes and area.
        added_energy = 2 * rod.a_left * height**2 / width
        cross_term = 2 * (2*rod.a_left*beta - rod.f_left) * height * width
        perturbed_error_sq = reference_error_squared(rod, trial)
        assert perturbed_error_sq == baseline_error_sq + added_energy + cross_term
        assert perturbed_error_sq > baseline_error_sq
        yield "fit_plus_relu_hat", width, height, beta, loss, trial


def sharp_trial(rod, end):
    theta = rod.resistance(end) / rod.resistance(ONE)

    def with_extremizer(x):
        error = rod.resistance(min(x, end)) - theta * rod.resistance(x)
        return rod.exact_value(x) + error

    return quadratic_trial(with_extremizer, (end,))


def run():
    rows = []
    for a_left, a_right in ((1, 1), (1, 10), (1, 100), (1, 10000),
                             (10, 1), (100, 1), (10000, 1)):
        rod = Rod(Q(a_left), Q(a_right))
        windows = {"resistance_half": rod.resistance_midpoint(), "geometric_left": MID}
        # Zero-error control exercises both integrations in every material regime.
        exact = quadratic_trial(rod.exact_value)
        assert reference_error_squared(rod, exact) == 0
        assert all(certificate_squared(rod, exact, end) == 0 for end in windows.values())
        fitted = list(fitted_trials(rod))
        for window, end in windows.items():
            theta = rod.resistance(end) / rod.resistance(ONE)
            cases = fitted + [("sharp_for_window", "", "", "", "", sharp_trial(rod, end))]
            for name, width, height, beta, loss, trial in cases:
                error_sq = reference_error_squared(rod, trial)
                eta_sq = certificate_squared(rod, trial, end)
                assert 0 < error_sq <= eta_sq <= error_sq / theta
                if name == "sharp_for_window":
                    assert eta_sq == error_sq / theta
                ratio = eta_sq / error_sq
                rows.append({
                    "a_left": a_left, "a_right": a_right,
                    "f_left": rod.f_left, "f_right": rod.f_right,
                    "trial": name, "hat_halfwidth": width, "hat_height": height,
                    "training_beta": beta, "sampled_loss": loss, "window": window,
                    "window_end": end, "resistance_fraction": theta,
                    "energy_error_sq": error_sq, "certificate_sq": eta_sq,
                    "effectivity_sq": ratio, "effectivity_approx": format(sqrt(ratio), ".10g"),
                })
    return rows


if __name__ == "__main__":
    data = run()
    output = Path(__file__).with_suffix(".csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print(f"Verified {len(data)} rows and 14 zero-error controls. Wrote {output.name}.")
