"""Certified global compliance on a mirrored pair of half rectangles.

Four load-independent-of-x half problems bound any piecewise-affine-in-y
load in the supported family, for every positive material contrast.
Each half block is solved once per explicit model, solely from its geometry
and polynomial load. No reference solution or observations enter the bounds.
"""

from dataclasses import dataclass, field

from modal_core import (F, HALF, ONE, Mode, Projection, bubble, derivative,
                        legendre, moment)


@dataclass(frozen=True)
class HalfBlock:
    lower: F
    upper: F
    primal_dofs: int
    flux_dofs: int


def _half_block(degree, neumann, parity):
    # Inward normal coordinate s=2r ranges from the exterior boundary to
    # the material interface. N and D identify the condition at s=1.
    s = (F(0), F(1))
    one_minus_s = (F(1), F(-1))
    g = legendre(parity)
    interior = tuple(bubble(i) for i in range(1, degree))

    def gram(a, b):
        x, y = a
        X, Y = b
        return (2 * moment(derivative(x), derivative(X)) * moment(y, Y)
                + HALF * moment(x, X) * moment(derivative(y), derivative(Y)))

    primal = Projection(gram, lambda b: HALF * moment(ONE, b[0]) * moment(g, b[1]))
    primal_x = (s,) + interior if neumann else interior
    for i, y in enumerate(interior, 1):
        if (i + 1) % 2 == parity:
            for x in primal_x:
                primal.add((x, y))

    # tau=((1-s)*g/2,0) is equilibrated and has zero interface normal.
    # For a Neumann interface the stream is zero there. For Dirichlet
    # its trace is free, and only the constant stream can be discarded.
    flux = Projection(gram, lambda b: -HALF**2 * moment(one_minus_s, b[0])
                      * moment(g, derivative(b[1])))
    stream_x = ((one_minus_s,) if neumann else (ONE, legendre(1))) + interior
    stream_y = (ONE, legendre(1)) + interior
    for j, y in enumerate(stream_y):
        if j % 2 != parity:
            for x in stream_x:
                if x != ONE or y != ONE:
                    flux.add((x, y))
    norm_lift = HALF**3 * moment(one_minus_s, one_minus_s) * moment(g, g)
    upper = norm_lift - flux.captured
    if not 0 <= primal.captured <= upper:
        raise ArithmeticError("Inconsistent half-domain energy enclosure")
    return HalfBlock(primal.captured, upper, len(primal.modes), len(flux.modes))


@dataclass
class ComplianceModel:
    degree: int
    blocks: dict = field(default_factory=dict)

    def block(self, neumann, parity):
        key = (neumann, parity)
        if key not in self.blocks:
            self.blocks[key] = _half_block(self.degree, neumann, parity)
        return self.blocks[key]


def prepare(degree=6, *, eager=False):
    """Create a fresh explicit offline model, optionally building all four blocks."""
    if not isinstance(degree, int) or degree < 2:
        raise ValueError("The half-domain polynomial degree must be at least two")
    model = ComplianceModel(degree)
    if eager:
        for neumann in (True, False):
            for parity in (0, 1):
                model.block(neumann, parity)
    return model


def _load_channels(loads):
    """Extract (1,L1(y)) coefficients on each side after exact cancellations."""
    channels = []
    for side in ("left", "right"):
        coefficients = {}
        for mode in loads:
            for i, x in enumerate(getattr(mode, side)):
                if not x:
                    continue
                for j, y in enumerate(mode.y):
                    if y:
                        key = (i, j)
                        coefficients[key] = coefficients.get(key, F(0)) + x*y
        if any(value and (i or j > 1) for (i, j), value in coefficients.items()):
            return None
        slope = HALF * coefficients.get((0, 1), F(0))
        channels.append((coefficients.get((0, 0), F(0)) + slope, slope))
    return channels


def primal_energy_value(problem, trial):
    """Evaluate A(v,v)-2(f,v) after collecting equal y factors of the trial."""
    rows = {}
    for mode, coefficient in trial.items():
        coefficient = F(coefficient)
        if not coefficient:
            continue
        blocks = rows.setdefault(mode.y, ([], []))
        for row, poly in zip(blocks, (mode.left, mode.right)):
            if len(row) < len(poly):
                row.extend([F(0)] * (len(poly) - len(row)))
            for i, value in enumerate(poly):
                if value:
                    row[i] += coefficient * value
    compressed = {Mode(left, right, y): F(1) for y, (left, right) in rows.items()}
    return problem.primal_value(compressed)


def bounds(problem, trial, model, *, primal_value=None):
    """Enclose the squared energy error of any conforming polynomial trial.

    primal_value, when supplied, must be problem.primal_value(trial) already
    computed for the very same state. A fresh evaluation validates the field.
    On an unsupported load no partial bound is returned. Only newly activated
    blocks incur an offline solve in a lazy model.
    """
    channels = _load_channels(problem.loads)
    if channels is None:
        return dict(status="unsupported", reason="load outside piecewise span{1,L1(y)}")
    value = primal_energy_value(problem, trial) if primal_value is None else F(primal_value)
    k = problem.kappa
    left, right = channels
    energy_low = energy_high = F(0)
    primal_dofs = flux_dofs = new_primal_dofs = new_flux_dofs = 0
    active = []
    for j, (lval, rval) in enumerate(zip(left, right)):
        # m=(u_L+k*u_R)/(1+k) has homogeneous Neumann data at the
        # interface. d=u_L-u_R vanishes there. Their energies decouple.
        weight_n = (lval + rval)**2 / (1 + k)
        weight_d = k * (lval - rval/k)**2 / (1 + k)
        for neumann, weight in ((True, weight_n), (False, weight_d)):
            if not weight:
                continue
            new = (neumann, j) not in model.blocks
            block = model.block(neumann, j)
            active.append(("N" if neumann else "D") + str(j))
            energy_low += weight * block.lower
            energy_high += weight * block.upper
            primal_dofs += block.primal_dofs
            flux_dofs += block.flux_dofs
            if new:
                new_primal_dofs += block.primal_dofs
                new_flux_dofs += block.flux_dofs
    upper = value + energy_high
    lower = max(F(0), value + energy_low)
    if not 0 <= lower <= upper:
        raise ArithmeticError("The global compliance and primal value are inconsistent")
    return dict(status="bounded", degree=model.degree, lower_sq=lower, upper_sq=upper,
                compliance_lower_sq=energy_low, compliance_upper_sq=energy_high,
                primal_value=value, active_blocks=tuple(active), primal_dofs=primal_dofs,
                flux_dofs=flux_dofs, new_primal_dofs=new_primal_dofs,
                new_flux_dofs=new_flux_dofs)
