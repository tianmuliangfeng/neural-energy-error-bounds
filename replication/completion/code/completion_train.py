"""Frozen 37-parameter temperature fields for the preregistered delivery study."""
from fractions import Fraction
from hashlib import sha256

import phase6_train as deep
from phase7_train import weight_bytes
from phase8_train import _bind_grid, fit_shallow, resistance_gram, train_case, training_grid


def reciprocal_grid(net, cells):
    """Use the true load at physical Simpson nodes in the discrete Ritz objective."""
    a,k = float(Fraction(net["interface"])),float(Fraction(net["kappa"]))
    R = a+(1-a)/k
    mapped = net.get("coordinate","physical")=="resistance"
    grid = []
    for q,y,b,bq,by,w,material,slope in training_grid(net,cells):
        x = (q*R if q<=a/R else a+(q*R-a)*k) if mapped else q
        f = 1/(1+x+y)
        # The historical Gram routine uses w in the load and w*material in
        # the stiffness. This reweighting changes only the former.
        grid.append((q,y,b,bq,by,w*f,material/f,slope))
    return grid


def fit(interface,kappa,load,coordinate):
    if load=="constant":
        network,trace,_ = train_case(interface,kappa,coordinate,"legacy")
        return network,trace
    if load!="reciprocal":
        raise ValueError("Unknown source")
    a,k = Fraction(interface),Fraction(kappa)
    features,history = fit_shallow(a,k,coordinate)
    model = deep.initial_network(features)
    if coordinate=="resistance":
        model["coordinate"] = coordinate
    model["load"] = load
    optimize = _bind_grid(deep.fit_hidden_and_output,train_grid=reciprocal_grid,
                          fit_output=_bind_grid(deep.fit_output,gram_system=resistance_gram))
    initial,network,updates = optimize(model)
    trace = dict(interface=str(a),kappa=str(k),coordinate=coordinate,load=load,
                 shallow_initialization="unit-source Ritz dictionary, recomputed on this geometry",
                 shallow_history=history,deep_history=updates,
                 deep_initial_weights_sha256=sha256(weight_bytes(initial)).hexdigest(),
                 weights_sha256=sha256(weight_bytes(network)).hexdigest())
    return network,trace
