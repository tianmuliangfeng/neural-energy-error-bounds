"""Cold fitted adaptive Q1 finite elements with an exact squared stopping target."""

from fractions import Fraction as F
from time import perf_counter

from adaptive_fem_2d import Grid, LOADS, adaptive_path, audit
from modal_core import ONE, Mode, affine, at, moment, plus, primitive, scale
from phase5_certify import root_text
from phase5_data import ratio


class PolynomialLoad:
    """Local source and lift moments of a sum of separable polynomial modes."""

    def __init__(self,interface,modes):
        self.interface = interface
        self.modes = []
        for m in modes:
            if not isinstance(m,Mode):
                raise ValueError("A polynomial source requires left/right/y modes")
            pl = scale(primitive(m.left),interface)
            pr = plus((at(pl,1),),scale(primitive(m.right),1-interface))
            self.modes.append((m.left,m.right,m.y,pl,pr))
        self.cells = {}

    def cell_moments(self,x0,x1,y0,y1,right):
        key = x0,x1,y0,y1,right
        if key in self.cells:
            return self.cells[key]
        start,width = (self.interface,1-self.interface) if right else (F(0),self.interface)
        midpoint_shift = (F(-1,2),F(1))
        value = [F(0)]*8
        lifts = []
        for left,rhs,yp,pl,pr in self.modes:
            x = affine(rhs if right else left,(x0-start)/width,(x1-x0)/width)
            y = affine(yp,y0,y1-y0)
            p = affine(pr if right else pl,(x0-start)/width,(x1-x0)/width)
            xm,xs = moment(x,ONE),moment(x,midpoint_shift)
            ym,yt = moment(y,ONE),moment(y,midpoint_shift)
            pm,ps = moment(p,ONE),moment(p,midpoint_shift)
            for i,term in enumerate((xm*ym,xs*ym,xm*yt,xs*yt,pm*ym,ps*ym,pm*yt)):
                value[i] += term
            value[7] += moment(p,p)*moment(y,y)
            value[7] += 2*sum((moment(p,q)*moment(y,z) for q,z in lifts),F(0))
            lifts.append((p,y))
        self.cells[key] = tuple(value)
        return self.cells[key]


def audit_field(interface,kappa,field,load="constant"):
    """Rebuild and certify a serialized field; verify the conforming boundary trace."""
    interface,kappa = ratio(interface),ratio(kappa)
    if kappa<=0:
        raise ValueError("Material coefficient must be positive")
    xs,ys = (tuple(map(ratio,field[key])) for key in ("xs","ys"))
    if any(len(axis)<2 or axis[0]!=0 or axis[-1]!=1 or any(a>=b for a,b in zip(axis,axis[1:]))
           for axis in (xs,ys)):
        raise ValueError("Both mesh axes must increase from zero to one")
    grid=Grid(xs,ys,interface)
    temperature,stream = (tuple(map(ratio,field[key])) for key in ("temperature","stream"))
    if len(temperature)!=len(xs)*len(ys) or len(stream)!=len(temperature):
        raise ValueError("The nodal arrays must match the fitted grid")
    if any(temperature[j*len(xs)+i] for j in range(len(ys)) for i in range(len(xs))
           if i in (0,len(xs)-1) or j in (0,len(ys)-1)):
        raise ValueError("The temperature field must have zero exterior trace")
    if not isinstance(load,str):
        load=PolynomialLoad(interface,load)
    eta,primal,dual,_=audit(grid,kappa,load,temperature,stream)
    return eta,primal,dual


def solve_fem(interface, kappa, target_sq, *, load="constant", max_cells=16384,
              max_steps=24, return_field=False):
    """Start from an empty mesh state; target_sq is the exact permissible error squared.

    A budget exit still returns the field and the last rigorous upper bound.
    The optional field contains row-major nodal temperatures and the stream
    correction defining the equilibrated flux. Output serialization is external.
    """
    start = perf_counter()
    interface,kappa,target_sq = ratio(interface),ratio(kappa),ratio(target_sq)
    if not 0<interface<1 or kappa<=0 or target_sq<=0:
        raise ValueError("Require an interior interface, positive material and positive squared target")
    if type(max_steps) is not int or max_steps<1 or type(max_cells) is not int or max_cells<4:
        raise ValueError("At least four initial cells and one solve are required")
    if isinstance(load,str):
        if load not in LOADS:
            raise ValueError("Unknown named load")
    else:
        load = PolynomialLoad(interface,load)
    history = []
    for grid,temperature,stream,row in adaptive_path(interface,kappa,target_sq,load,max_cells,max_steps):
        history.append(row)
    eta = row["eta_sq"]
    result = dict(decision="certified" if row["passed"] else "budget_exhausted",
                  target_sq=target_sq,eta_sq=eta,upper_sq=eta,U=root_text(eta,upward=True),
                  primal_dofs=row["primal_dofs"],flux_dofs=row["dual_dofs"],cells=row["cells"],
                  levels=len(history),iterations=row["cumulative_pcg_iters"],
                  cell_audits=row["cumulative_cell_audits"],primal_score=row["primal_score"],
                  dual_energy=row["dual_energy"])
    if return_field:
        result["field"] = dict(xs=grid.xs,ys=grid.ys,temperature=temperature,stream=stream)
        result["history"] = history
    result["seconds"] = perf_counter()-start
    return result
