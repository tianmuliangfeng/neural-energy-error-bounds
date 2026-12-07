"""Independent manufactured moment and signed non-dyadic FMA controls."""
from fractions import Fraction as F
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from external_adapter import BUILD, encode_model, integrate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from completion_cert_check import polynomial_functional
from completion_load import chebyshev, projected_modes
from modal_core import at
from phase5_data import DiffusionCase


def check_affine_jet(folder):
    # At the origin, every preactivation is zero and tanh'(0)=1.
    # Thus v and both derivatives of the unwrapped N have exact rational values.
    first = [[F(2,7),F(-1,5)],[F(-5,3),F(3,13)],[F(4,9),F(-2,3)]]
    second = [[F(-2,3),F(5,7),F(1,3)], [F(4,9),F(-3,7),F(1,9)]]
    last = [F(-7,11),F(2,3)]
    bias = F(1,13)
    model = dict(architecture="dense_tanh2", W1=first, b1=[0,0,0],
                 W2=second, b2=[0,0], w3=last, b3=bias)
    filename = "jet.txt"
    (folder/filename).write_text(encode_model(model), encoding="ascii")
    exe = BUILD / ("external_adapter.exe" if os.name == "nt" else "external_adapter")
    command = [str(exe),"--jet",filename,"0","0","0","0"]
    raw = subprocess.check_output(command, cwd=folder, text=True, encoding="ascii")
    jet = [list(map(F, line.split())) for line in raw.splitlines()]
    expected = [bias] + [sum(last[k]*second[k][j]*first[j][i]
                              for k in range(2) for j in range(3)) for i in (0,1)]
    if len(jet)!=3 or not all(l<=value<=h for (l,h),value in zip(jet,expected)):
        raise AssertionError("Exact rational value/gradient outside the upstream jet enclosure.")
    return [dict(lower=str(l), upper=str(h), exact=str(value))
            for (l,h),value in zip(jet,expected)]


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        jet = check_affine_jet(folder)
        path = folder/"manufactured.json"
        data = dict(architecture="dense_tanh2", W1=[[1,-2],[-3,1]], b1=[0,1],
                    W2=[[1,-2],[3,1]], b2=[1,0], w3=[0,0], b3=1)
        checks = []
        alpha = F(3,8)
        for kappa,load,coord in ((1,"constant","physical"),(7,"constant","resistance"),
                                 (7,"reciprocal","physical"),(7,"reciprocal","resistance")):
            data.update(interface=str(alpha), kappa=kappa, load=load, coordinate=coord)
            path.write_text(json.dumps(data), encoding="utf-8")
            rows = integrate(path, [F(1),F(1,10**7)], 203, 10)
            exact = polynomial_functional(DiffusionCase(alpha,kappa,projected_modes(alpha,load,24)),
                                          coord,F(1))
            pad = F(1,8*abs(at(chebyshev(25),-2))) if load=="reciprocal" else F(0)
            if load=="constant" and kappa==1 and exact!=F(-1,30):
                raise AssertionError("Constant-load independent exact solution mismatch.")
            if [r["status"] for r in rows] != ["reached","leaf_budget"]:
                raise AssertionError("Expected both a reached and a censored target.")
            for row in rows:
                if not F(row["lower"]) <= exact-pad <= exact+pad <= F(row["upper"]):
                    raise AssertionError("Independent moments outside the external enclosure.")
                cells = row["cells"]
                if (cells-2)%3 or row["box_evals"]!=2+4*((cells-2)//3) or row["point_evals"]:
                    raise AssertionError("Incorrect work counters.")
            checks.append(dict(kappa=kappa,load=load,coordinate=coord,reference_lower=str(exact-pad),
                               reference_upper=str(exact+pad),targets=rows))
        print(json.dumps(dict(exact_rational_jet=jet,manufactured=checks), indent=2))


if __name__=="__main__":
    main()
