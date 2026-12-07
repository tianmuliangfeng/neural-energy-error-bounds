"""Independent identities for dense tensor cubature and its trained oblique network."""

from fractions import Fraction as F
from pathlib import Path

from phase5_data import DiffusionCase, case_from_json, read_network
from phase5_dense_integral import energy_interval as dense
from phase5_integral import energy_interval as separable
from select_modes_2d import load_family


def unit(wx,wy,bias,coefficient,kink=0):
    return dict(wx=str(wx),wy=str(wy),bias=str(bias),coefficient=str(coefficient),abs_weight=str(kink))


def overlaps(a,b):
    return max(a["lower"],b["lower"])<=min(a["upper"],b["upper"])


def main():
    case = DiffusionCase(F(1,3),F(3,2),load_family("split_y"))
    axis = dict(architecture="dense_tanh",bias="1/2",units=[
        unit(1,0,F(-1,4),F(1,3),F(3,2)),unit(0,2,F(-1,3),F(-1,4))])
    product = dict(architecture="separable_tanh",
                   x_features=[None,dict(weight="1",bias="-1/4",abs_weight="3/2")],
                   y_features=[None,dict(weight="2",bias="-1/3")],
                   terms=[dict(ix=0,iy=0,coefficient="1/2"),dict(ix=1,iy=0,coefficient="1/3"),
                          dict(ix=0,iy=1,coefficient="-1/4")])
    a = dense(case,axis,abs_tol=F(1,10**6))
    b = separable(case,product,abs_tol=F(1,10**9))
    assert a["converged"] and b["converged"] and a["lower"] <= b["lower"] <= b["upper"] <= a["upper"]

    symmetric = DiffusionCase(F(1,3),F(3,2),load_family("constant"))
    left = dict(architecture="dense_tanh",bias="1/2",
                units=[unit(2,3,F(-1,5),F(3,4),F(1,2))])
    # Reflect y into 1-y. Dirichlet energy and the constant forcing are invariant.
    right = dict(architecture="dense_tanh",bias="1/2",
                 units=[unit(2,-3,F(14,5),F(3,4),F(1,2))])
    assert overlaps(dense(symmetric,left,abs_tol=F(1,10**6)),dense(symmetric,right,abs_tol=F(1,10**6)))

    # Two truly oblique opposite arguments cancel identically. v=(2/3)e.
    constant = DiffusionCase(F(1,2),F(1),load_family("constant"))
    cancel = dict(architecture="dense_tanh",bias="2/3",
                  units=[unit(1,2,F(1,7),F(2,5),1),unit(-1,-2,F(-1,7),F(2,5),-1)])
    exact = F(2,3)**2/45-F(2,3)/18
    poly = dense(constant,cancel,abs_tol=F(1,10**6))
    assert poly["lower"] <= exact <= poly["upper"]

    path = Path(__file__).with_name("phase5_weights_dense.json")
    case,net = case_from_json(path),read_network(path)
    assert any(F(u["wx"])*F(u["wy"])*F(u["coefficient"]) for u in net["units"])
    capped = dense(case,net,abs_tol=F(1,10**8),max_panels=2)
    coarse = dense(case,net,abs_tol=F(1,10**5))
    fine = dense(case,net,abs_tol=F(1,10**8))
    assert not capped["converged"] and capped["panels"]==2 and overlaps(capped,fine)
    assert coarse["converged"] and fine["converged"]
    assert coarse["lower"] <= fine["lower"] <= fine["upper"] <= coarse["upper"]
    assert fine["width"] < coarse["width"]
    print("Checked axis-aligned/kink equivalence, oblique reflection and exact oblique cancellation.")
    print(f"Trained dense net: two-panel budget exit, nested {coarse['panels']}/{fine['panels']} "
          f"rectangles, final F width {float(fine['width']):.5g}.")


if __name__ == "__main__":
    main()
