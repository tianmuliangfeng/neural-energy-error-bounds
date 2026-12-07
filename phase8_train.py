"""Fit the four phase-eight 2-4-4-1 predictors using only the PDE and Ritz energy."""

from decimal import localcontext
from fractions import Fraction
from hashlib import sha256
from time import perf_counter
from types import FunctionType

import phase5_train as shallow
import phase6_train as deep
import phase7_train as previous
from phase8_optimize import fit_improved


PARAMETERS = 37


def _bind_grid(function, **grid_operations):
    """Run the immutable historical search with local replacement grid operations.

    The historical optimizers obtain their grids from module globals. A private
    globals dictionary keeps their search bytecode, tie breaks and loop counts
    intact without patching shared modules or modifying preregistered sources.
    """
    return FunctionType(function.__code__, function.__globals__ | grid_operations,
                        function.__name__, function.__defaults__, function.__closure__)


class ResistanceRitzGrid(shallow.RitzGrid):
    def __init__(self, cells, kappa, load, interface):
        super().__init__(cells, kappa, load, interface)
        resistance = interface + (1-interface)/kappa
        self.slopes = [shallow.decimal(1/resistance), shallow.decimal(1/(kappa*resistance))]
        for side, (lo, hi) in enumerate(((0, interface/resistance), (interface/resistance, 1))):
            _, physical_weights = self.grids[side]
            nodes = [shallow.decimal(lo+(hi-lo)*i/cells) for i in range(cells+1)]
            self.grids[side] = nodes, physical_weights

    def _values(self, axis_grid, feature):
        vals, grads = super()._values(axis_grid, feature)
        if axis_grid < 2:
            grads = [self.slopes[axis_grid]*z for z in grads]
        return vals, grads


def coordinate_data(interface, kappa, coordinate):
    resistance = interface+(1-interface)/kappa
    if coordinate == "resistance":
        return ((0., float(interface/resistance), float(1/resistance)),
                (float(interface/resistance), 1., float(1/(kappa*resistance))))
    if coordinate == "physical":
        return ((0., float(interface), 1.), (float(interface), 1., 1.))
    raise ValueError(f"Unknown coordinate {coordinate}")


def training_grid(net, cells):
    interface, kappa = Fraction(net["interface"]), Fraction(net["kappa"])
    sides = coordinate_data(interface, kappa, net.get("coordinate", "physical"))
    grid = []
    for (lo, hi, a), (qlo, qhi, slope) in zip(
            ((0.,float(interface),1.), (float(interface),1.,float(kappa))), sides):
        for i, (_, wx) in enumerate(deep.simpson(lo, hi, cells)):
            q = qlo+(qhi-qlo)*i/cells
            for y, wy in deep.simpson(0.,1.,2*cells):
                bq, by = q*(1-q), y*(1-y)
                grid.append((q,y,bq*by,(1-2*q)*by,bq*(1-2*y),wx*wy,a,slope))
    return grid


def resistance_gram(net, grid):
    size = 1+len(net["b2"])
    gram = [[0.]*(i+1) for i in range(size)]
    rhs = [0.]*size
    for q,y,b,bq,by,weight,k,slope in grid:
        vals, dq, dy = deep.layer_activations(net,q,y)
        vx = [slope*bq]+[slope*(bq*h+b*d) for h,d in zip(vals,dq)]
        vy = [by]+[by*h+b*d for h,d in zip(vals,dy)]
        rhs[0] += weight*b
        for i,h in enumerate(vals,1):
            rhs[i] += weight*b*h
        for i,row in enumerate(gram):
            wx, wy = weight*k*vx[i], weight*k*vy[i]
            for j in range(i+1):
                row[j] += wx*vx[j]+wy*vy[j]
    return gram, rhs


def fit_shallow(interface, kappa, coordinate):
    if coordinate == "physical":
        return shallow.fit("constant",kappa,interface,neurons=4,cells=32)
    if coordinate != "resistance":
        raise ValueError(f"Unknown coordinate {coordinate}")
    with localcontext() as context:
        context.prec = 45
        fit = _bind_grid(shallow.fit_grid, RitzGrid=ResistanceRitzGrid)
        return fit("constant",kappa,interface,4,32)


def schedule(training):
    shared = dict(parameter_count=PARAMETERS, shallow_neurons=4,
                  shallow_candidates_per_stage=[1,70,69,68,67],
                  shallow_simpson_cells_per_material=32, shallow_check_cells=64)
    if training == "legacy":
        return shared | dict(deep_coarse_fits=129, deep_fine_fits=1,
                             simpson_cells_per_material=[12,32], deep_hidden_sweeps=2)
    if training == "improved":
        from phase8_optimize import BUDGET, NX, NY
        return shared | dict(gradient_evaluations=BUDGET, gauss_nodes_per_side=[NX,NY],
                             output_refit_nodes_per_side=[2*NX,2*NY])
    raise ValueError(f"Unknown training method {training}")


def train_case(interface, kappa, coordinate, training):
    start = perf_counter()
    interface, kappa = Fraction(interface), Fraction(kappa)
    budget = schedule(training)
    if not 0 < interface < 1 or kappa <= 0:
        raise ValueError("Invalid material input")
    if coordinate == "physical" and training == "legacy":
        network, trace, costs = previous.train_case(interface,kappa)
        trace.update(coordinate=coordinate, training=training, budget=budget)
        return network, trace, costs
    features, first_history = fit_shallow(interface,kappa,coordinate)
    model = deep.initial_network(features)
    if coordinate == "resistance":
        model["coordinate"] = coordinate
    intermediate = perf_counter()
    if training == "legacy":
        fit = _bind_grid(deep.fit_hidden_and_output,train_grid=training_grid,
                         fit_output=_bind_grid(deep.fit_output,gram_system=resistance_gram))
        initial, network, deep_history = fit(model)
    else:
        sides = coordinate_data(interface,kappa,coordinate)
        initial, network, deep_history = fit_improved(model,sides)
    final = perf_counter()
    trace = dict(interface=str(interface),kappa=str(kappa),coordinate=coordinate,training=training,
                 budget=budget, shallow_weights_sha256=sha256(previous.weight_bytes(features)).hexdigest(),
                 deep_initial_weights_sha256=sha256(previous.weight_bytes(initial)).hexdigest(),
                 weights_sha256=sha256(previous.weight_bytes(network)).hexdigest(),
                 shallow_history=first_history, deep_history=deep_history)
    return network, trace, dict(shallow_seconds=intermediate-start,deep_seconds=final-intermediate,
                                training_seconds=perf_counter()-start)
