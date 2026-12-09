"""Regression checks for the arbitrary-depth path, including an analytic full integral."""
from fractions import Fraction as F
import json
from pathlib import Path
import tempfile

from deep_verified import DeepIntegral, DiffusionCase, activate, integrate_file, mapped, projected_modes
from ours import run


def scalar(depth, bias):
    return dict(architecture="dense_tanh_layers",
                hidden=[dict(weight=[[1,0]],bias=["-1/2"])] +
                       [dict(weight=[[1]],bias=[0]) for _ in range(depth-1)],
                output_weight=[1],output_bias=bias)


def check():
    flat=activate()
    a,k=F(1,3),F(8)
    case=DiffusionCase(a,k,projected_modes(a,"constant"))
    for depth in (1,3,4):
        for coord in ("physical","resistance"):
            net=scalar(depth,0)
            model=DeepIntegral(case,net,coord,"constant")
            # tanh(0)=0 and tanh'(0)=1 at all layers; exact network gradient at the centre.
            for value,exact in zip(model.jets.node_field(F(1,2),F(1,2)),
                                   (F(0),F(1,16),F(0)),strict=True):
                assert value[0]<=exact*model.unit<=value[1]
    # Constant readout: exact 1D polynomial moments, including the material metric.
    net=scalar(4,1)
    net["output_weight"]=[0]
    for coord in ("physical","resistance"):
        model=DeepIntegral(case,net,coord,"constant")
        split=mapped(case,a) if coord=="resistance" else a
        exact=F(0)
        for side,(lo,hi) in enumerate(((F(0),split),(split,F(1)))):
            cx,cy,j=model.jets.coefficients[side]
            bx=lambda t:t*t/2-t**3/3
            bx2=lambda t:t**3/3-t**4/2+t**5/5
            db2=lambda t:t-2*t*t+4*t**3/3
            exact+=cx*(db2(hi)-db2(lo))/30+cy*(bx2(hi)-bx2(lo))/3-j*(bx(hi)-bx(lo))/3
        lo,hi=model.tighten(F(1,10**7),16)
        assert lo<=exact<=hi
    # The two independent implementations and different node arithmetic enclose the same integrals.
    for stem in ("a0_k1_constant_physical","a1_k2_reciprocal_resistance"):
        p=flat/"completion/evidence/weights"/(stem+".json")
        base=run(p,["1/10000"],128,30)["terminal"]
        ext=integrate_file(p,["1/10000"],128,30)["terminal"]
        assert max(F(base["lower"]),F(ext["lower"]))<=min(F(base["upper"]),F(ext["upper"]))
    # An interrupted sweep must still return the complete bootstrap for all three targets.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"deep.json"
        p.write_text(json.dumps(dict(network=scalar(4,0),interface="1/3",kappa=8,
                                     load="constant",coordinate="physical")),encoding="utf-8")
        res=integrate_file(p,["1e-20","1e-21","1e-22"],2,1e-12)
        assert len(res["checkpoints"])==3 and all(Q["cells"]==2 for Q in res["checkpoints"])
    print("Checked three depths at analytic nodes, two exact material integrals, "
          "two archived-network intersections, and interrupted enclosures.")


if __name__=="__main__":
    check()
