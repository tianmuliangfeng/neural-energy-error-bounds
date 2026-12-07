"""Exact polynomial interface-rank experiment. Run with standard Python."""

import csv
from fractions import Fraction as Q
from pathlib import Path


class Polynomial(dict):
    """Sparse rational polynomial in x,y, keyed by exponent pairs."""

    def __init__(self, terms=0):
        if isinstance(terms, (int, Q)):
            terms = {(0, 0): terms}
        super().__init__((key, Q(value)) for key, value in terms.items() if value)

    def __add__(self, other):
        terms = self.copy()
        for key, value in Polynomial(other).items():
            terms[key] = terms.get(key, 0) + value
        return Polynomial(terms)

    __radd__ = __add__

    def __mul__(self, other):
        terms = {}
        other = Polynomial(other)
        for (i, j), a in self.items():
            for (k, l), b in other.items():
                key = (i+k, j+l)
                terms[key] = terms.get(key, 0) + a*b
        return Polynomial(terms)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-Polynomial(other))

    def __rsub__(self, other):
        return Polynomial(other) + (-self)

    def derivative(self, axis):
        terms = {}
        for (i, j), value in self.items():
            if axis == "x" and i:
                terms[i-1, j] = i*value
            if axis == "y" and j:
                terms[i, j-1] = j*value
        return Polynomial(terms)

    def primitive(self, axis):
        if axis == "x":
            return Polynomial({(i+1, j): v/(i+1) for (i, j), v in self.items()})
        return Polynomial({(i, j+1): v/(j+1) for (i, j), v in self.items()})

    def trace(self, axis, at):
        terms = {}
        for (i, j), value in self.items():
            key, power = ((0, j), i) if axis == "x" else ((i, 0), j)
            terms[key] = terms.get(key, 0) + value * at**power
        return Polynomial(terms)


X = Polynomial({(1, 0): 1})
Y = Polynomial({(0, 1): 1})
ZERO = Polynomial()
MID = Q(1, 2)


def matrix_rank(rows):
    if not rows:
        return 0
    matrix = [list(row) for row in rows]
    rank = 0
    for column in range(len(matrix[0])):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][column]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        scale = matrix[rank][column]
        matrix[rank] = [v / scale for v in matrix[rank]]
        for i in range(rank+1, len(matrix)):
            scale = matrix[i][column]
            matrix[i] = [a - scale*b for a, b in zip(matrix[i], matrix[rank])]
        rank += 1
    return rank


def jump_at_interface(pieces):
    return pieces[1].trace("x", MID) - pieces[0].trace("x", MID)


def anchored_x_integral(pieces):
    """Integrate from x=0, matching the antiderivative at x=1/2."""
    left, right = [p.primitive("x") for p in pieces]
    return left, right + left.trace("x", MID) - right.trace("x", MID)


def recover_from_load(load, contrast, degree):
    # For this family s(0)=0, hence f(0,y)=2g(y).
    inferred_g = Q(1, 2) * load[0].trace("x", 0)
    c = (contrast + 3) / (2 * (contrast + 1))
    smooth_primitive = (c*X - X*X).primitive("x")
    global_part = c*inferred_g.primitive("y") - smooth_primitive*inferred_g.derivative("y")
    assert all(i <= 3 and j <= degree+1 for i, j in global_part)

    # h=[psi_x] satisfies h'=[f] and integral_0^1 h(y)dy=0.
    h = jump_at_interface(load).primitive("y")
    h -= h.primitive("y").trace("y", 1)
    # Expand h in the fixed zero-mean basis y^j-1/(j+1).
    coefficients = [h.get((0, j), Q(0)) for j in range(1, degree)]
    reconstructed = sum((a * (Polynomial({(0, j): 1}) - Q(1, j+1))
                         for j, a in enumerate(coefficients, start=1)), ZERO)
    assert reconstructed == h
    potential = (global_part, global_part + (X-MID)*reconstructed)
    tau_x = tuple(-v for v in anchored_x_integral(load))
    return potential, tau_x


def verify_trial(contrast, degree, g):
    c = (contrast + 3) / (2 * (contrast + 1))
    D = (contrast - 1) / (2 * (contrast + 1))
    s = (c*X - X*X, c*X - X*X + D)
    a = (Q(1), contrast)
    u = [p*g*(1/k) for p, k in zip(s, a)]
    flux_x = [k*p.derivative("x") for k, p in zip(a, u)]
    flux_y = [k*p.derivative("y") for k, p in zip(a, u)]
    load = [2*g - p*g.derivative("y").derivative("y") for p in s]

    assert u[0].trace("x", 0) == u[1].trace("x", 1) == ZERO
    assert all(p.trace("y", 0) == p.trace("y", 1) == ZERO for p in u)
    assert jump_at_interface(u) == jump_at_interface(flux_x) == ZERO
    potential, tau_x = recover_from_load(load, contrast, degree)
    assert jump_at_interface(potential) == jump_at_interface(tau_x) == ZERO
    for i in range(2):
        assert -flux_x[i].derivative("x") - flux_y[i].derivative("y") == load[i]
        assert -tau_x[i].derivative("x") == load[i]
        assert tau_x[i] + potential[i].derivative("y") == flux_x[i]
        assert -potential[i].derivative("x") == flux_y[i]

    jet = jump_at_interface([p.derivative("x") for p in potential])
    # The tangential flux deficit determines the same derivative jump.
    assert jet == -jump_at_interface(flux_y) == -D*g.derivative("y")
    return [jet.get((0, j), Q(0)) for j in range(degree)]


def run():
    rows = []
    for contrast in (Q(1, 10), Q(1), Q(10), Q(100)):
        for degree in (2, 3, 4, 5):
            tests = [Polynomial({(0, j+1): 1}) - Y for j in range(1, degree)]
            jets = [verify_trial(contrast, degree, g) for g in tests]
            weights = [Q((-1)**j * (j+1), j+2) for j in range(1, degree)]
            mixture = sum((w*g for w, g in zip(weights, tests)), ZERO)
            mixture_jet = verify_trial(contrast, degree, mixture)
            assert mixture_jet == [sum(w*jet[j] for w, jet in zip(weights, jets))
                                   for j in range(degree)]
            rank = matrix_rank(jets)
            assert rank == (degree-1 if contrast != 1 else 0)
            previous_mode = [Q(-1), Q(2)] + [Q(0)]*(degree-2)
            missing = matrix_rank([previous_mode, *jets]) - 1
            assert missing == max(rank-1, 0)
            # The quadratic coefficient of [psi_x] for g=y^3-y witnesses
            # the impossibility of representing this jump with 2y-1 alone.
            witness = jets[1][2] if degree >= 3 else ""
            rows.append({
                "a_right_over_a_left": contrast, "m": degree, "basis_cases": len(tests),
                "held_out_mixtures": 1, "jump_rank": rank,
                "directions_missing_with_2y_minus_1": missing,
                "y2_coefficient_for_cubic_witness": witness,
                "flux_recovery": "exact", "arithmetic": "rational coefficients",
            })
    return rows


if __name__ == "__main__":
    results = run()
    output = Path(__file__).with_suffix(".csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    count = sum(row["basis_cases"] + row["held_out_mixtures"] for row in results)
    print(f"Verified {count} exact polynomial cases and {len(results)} ranks. Wrote {output.name}.")
