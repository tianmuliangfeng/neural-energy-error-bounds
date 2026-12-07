"""Analytic and independent moment checks on synthetic (unregistered) weights."""
from fractions import Fraction as F
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ours import integrate
from completion_cert_check import polynomial_functional
from completion_load import chebyshev, projected_modes
from modal_core import at
from phase5_data import DiffusionCase


def main():
    # Zero output weights make the full field B(t) B(y). Both hidden layers
    # remain present in the frozen input and the normal decoder is used.
    data = dict(architecture="dense_tanh2", W1=[[1, 2], [3, -1]], b1=[0, 1],
                W2=[[1, 1], [2, 3]], b2=[1, 0], w3=[0, 0], b3=1)
    evidence = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"manufactured.json"
        for kappa, load, coord in (
                (1, "constant", "physical"), (7, "constant", "resistance"),
                (7, "reciprocal", "physical"), (7, "reciprocal", "resistance")):
            alpha = F(3, 8)
            data.update(interface=str(alpha), kappa=kappa, load=load, coordinate=coord)
            path.write_text(json.dumps(data), encoding="utf-8")
            row, = integrate(path, [F(1, 10**7)], 1024, 20)
            assert row["status"] == "reached", row
            case = DiffusionCase(alpha, kappa, projected_modes(alpha, load, 24))
            exact = polynomial_functional(case, coord, F(1))
            # Independent exact polynomial moments; |f-f24| <= 1/|T25(-2)|.
            # Since |B(t)B(y)| <= 1/16 and |Omega|=1, pad true F on both sides.
            pad = F(1, 8*abs(at(chebyshev(25), -2))) if load == "reciprocal" else F(0)
            if kappa == 1 and load == "constant":
                assert exact == F(-1, 30)
            assert F(row["lower"]) <= exact-pad <= exact+pad <= F(row["upper"]), row
            assert row["point_evals"] == 36*row["quadrature_panels"]
            assert row["box_evals"] == 2*row["cells"]-2
            assert F(row["width"]) <= F(row["target"])
            evidence.append(dict(load=load, coordinate=coord, kappa=kappa,
                                 independent_lower=str(exact-pad), independent_upper=str(exact+pad),
                                 **row))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
