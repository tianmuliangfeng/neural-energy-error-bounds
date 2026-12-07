"""Exact input convention for frozen neural networks and two-material diffusion."""

from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path

from modal_core import Mode
from select_modes_2d import load_family


@dataclass(frozen=True)
class DiffusionCase:
    interface: F
    kappa: F
    loads: tuple

    def __post_init__(self):
        object.__setattr__(self, "interface", F(self.interface))
        object.__setattr__(self, "kappa", F(self.kappa))
        object.__setattr__(self, "loads", tuple(self.loads))
        if not 0 < self.interface < 1 or self.kappa <= 0:
            raise ValueError("The interface must be interior and conductivity positive")


def ratio(value):
    if isinstance(value, bool) or not isinstance(value, (str,int,F)):
        raise ValueError("Use integer literals or exact rational strings for weights and coefficients")
    return F(value)


def _only_keys(record, required, optional=()):
    if not isinstance(record,dict) or not set(required) <= record.keys():
        raise ValueError(f"Missing a required parameter from {required}")
    unknown = record.keys() - set(required) - set(optional)
    if unknown:
        raise ValueError(f"Unrecognised parameters: {sorted(unknown)}")


def validate_network(net):
    if net.get("architecture") == "dense_tanh2":
        matrices = (net["W1"],net["W2"])
        biases = (net["b1"],net["b2"])
        inputs = 2
        for weights,bias in zip(matrices,biases):
            if not isinstance(weights,(list,tuple)) or not weights:
                raise ValueError("Each hidden layer needs a nonempty weight matrix")
            if not isinstance(bias,(list,tuple)) or len(bias)!=len(weights):
                raise ValueError("Hidden bias length must equal the number of rows")
            for row in weights:
                if not isinstance(row,(list,tuple)) or len(row)!=inputs:
                    raise ValueError("Dense weight matrix has the wrong input dimension")
                for value in row:
                    ratio(value)
            for value in bias:
                ratio(value)
            inputs = len(weights)
        if not isinstance(net["w3"],(list,tuple)) or len(net["w3"])!=inputs:
            raise ValueError("Output weight length must equal the second hidden width")
        for value in net["w3"]:
            ratio(value)
        ratio(net["b3"])
        return
    if net.get("architecture") == "dense_tanh":
        ratio(net["bias"])
        for unit in net["units"]:
            _only_keys(unit, ("wx","wy","bias","coefficient"), ("abs_weight",))
            for value in unit.values():
                ratio(value)
        return
    if net.get("architecture") != "separable_tanh":
        raise ValueError("Unknown network architecture")
    for axis in ("x","y"):
        features = net[axis+"_features"]
        for feature in features:
            if feature is not None:
                _only_keys(feature, ("weight","bias"), ("abs_weight",) if axis=="x" else ())
                for val in feature.values():
                    ratio(val)
    for term in net["terms"]:
        _only_keys(term, ("ix","iy","coefficient"))
        ratio(term["coefficient"])
        for axis in ("x","y"):
            number = term["i"+axis]
            if type(number) is not int or not 0 <= number < len(net[axis+"_features"]):
                raise ValueError("Term references an unknown activation")


def network_from_data(data):
    network = data.get("network",data)
    validate_network(network)
    return network


def read_network(path):
    return network_from_data(json.loads(Path(path).read_bytes()))


def case_from_json(path):
    return case_from_data(json.loads(Path(path).read_bytes()))


def case_from_data(data):
    load = data["load"]
    if isinstance(load,str):
        loads = load_family(load)
    else:
        loads = [Mode(*(tuple(ratio(c) for c in item[key]) for key in ("left","right","y"))) for item in load]
    return DiffusionCase(ratio(data["interface"]),ratio(data["kappa"]),loads)
