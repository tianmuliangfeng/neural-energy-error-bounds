"""Rebuild both stages of the frozen network for one constant-load material case.

Run this file without arguments to check the two historical development cases.
The benchmark supplies its material cases through train_case after protocol lock.
"""

import csv
from hashlib import sha256
import json
from time import perf_counter

from phase5_data import ratio
from phase5_train import fit
from phase6_train import HERE, fit_hidden_and_output, initial_network, json_text


def weight_bytes(network):
    """Canonical JSON including the final LF, the same serialization as phase six."""
    return json_text(network).encode("utf-8")


def train_case(interface, kappa):
    """Return frozen weight data, a deterministic training trace and measured costs."""
    start = perf_counter()
    interface, kappa = ratio(interface), ratio(kappa)
    shallow, first_history = fit("constant", kappa, interface, neurons=4, cells=32)
    intermediate = perf_counter()
    initial, network, deep_history = fit_hidden_and_output(initial_network(shallow))
    frozen = perf_counter()
    trace = {
        "interface": str(interface),
        "kappa": str(kappa),
        "shallow_weights_sha256": sha256(weight_bytes(shallow)).hexdigest(),
        "deep_initial_weights_sha256": sha256(weight_bytes(initial)).hexdigest(),
        "weights_sha256": sha256(weight_bytes(network)).hexdigest(),
        "shallow_history": first_history,
        "deep_history": deep_history,
    }
    cost = {
        "shallow_seconds": intermediate-start,
        "deep_seconds": frozen-intermediate,
        "training_seconds": perf_counter()-start,
    }
    return network, trace, cost


def check_development():
    """Compare every coordinate-search event, frozen weight and initial weight hash."""
    for stem,interface in (("centered","1/2"),("offcenter","2/5")):
        network, trace, cost = train_case(interface,2)
        shallow = json.loads((HERE/f"phase5_weights_{stem}.json").read_bytes())
        initial = (HERE/f"phase6_train_initial_{stem}.json").read_bytes()
        final = (HERE/f"phase6_weights_{stem}.json").read_bytes()
        if (weight_bytes(network) != final or
                trace["shallow_weights_sha256"] != sha256(weight_bytes(shallow)).hexdigest() or
                trace["deep_initial_weights_sha256"] != sha256(initial).hexdigest()):
            raise AssertionError(f"Different warm-start or frozen weights for {stem}")
        for stage,history in ((5,"shallow_history"),(6,"deep_history")):
            with (HERE/f"phase{stage}_train_{stem}.csv").open(encoding="utf-8",newline="") as stream:
                recorded = list(csv.DictReader(stream))
            rebuilt = [{k:str(v) for k,v in row.items()} for row in trace[history]]
            if recorded != rebuilt:
                raise AssertionError(f"Different phase-{stage} fitting trace for {stem}")
        print(f"{stem}: exact weights and both histories matched; "
              f"shallow {cost['shallow_seconds']:.3f}s, deep {cost['deep_seconds']:.3f}s, "
              f"total {cost['training_seconds']:.3f}s", flush=True)


if __name__=="__main__":
    check_development()
