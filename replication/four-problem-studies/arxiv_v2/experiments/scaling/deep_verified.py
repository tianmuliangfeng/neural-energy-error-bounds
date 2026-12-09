"""Materialwise Hermite integration for a finite list of rational affine/tanh layers."""
from fractions import Fraction as Q
from hashlib import sha256
from heapq import heappop
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baseline import activate
activate()
from completion_load import projected_modes
from completion_quadrature import AuditJets, Integration, hermite_rule
from ours import ReciprocalIntegration, integral_on_mesh
from phase5_data import DiffusionCase, ratio
from phase5_integral import Dyadic, clear_caches
from phase6_integral import NodeTanh, children, square
from phase6_jets import Majorants, magnitude
from phase8_cert import mapped, metric, resistance


def parameters(net):
    if net["architecture"] == "dense_tanh2":
        hidden = [{"weight":net["W1"], "bias":net["b1"]}, {"weight":net["W2"], "bias":net["b2"]}]
        out, bias = net["w3"], net["b3"]
    elif net["architecture"] == "dense_tanh_layers":
        hidden, out, bias = net["hidden"], net["output_weight"], net["output_bias"]
    else:
        raise ValueError("Unsupported real-network representation")
    width = 2
    layers = []
    for layer in hidden:
        if not layer["bias"] or len(layer["weight"]) != len(layer["bias"]):
            raise ValueError("Bias/weight row count mismatch")
        rows = []
        for w, b in zip(layer["weight"], layer["bias"], strict=True):
            if len(w) != width:
                raise ValueError("Wrong input width")
            rows.append((tuple(map(ratio,w)),ratio(b)))
        layers.append(rows)
        width = len(rows)
    if not layers or len(out) != width:
        raise ValueError("At least one hidden layer and a scalar readout required")
    return layers, (tuple(map(ratio,out)),ratio(bias))


class LayerJets(AuditJets):
    """Reuse the original interval/majorant operations and physical density recurrence."""
    def __init__(self, geom, coeffs, bits, n, tanh, params, rule):
        self.case,self.coefficients,self.order = geom,coeffs,2*n
        self.algebra = Majorants(self.order,bits)
        self.dy,self.unit = self.algebra.dy,self.algebra.unit
        self.activation_engine = tanh
        self.b,self.h = rule[2:]
        self.force_cache = {}
        layers, (out, bias) = params
        self.layers = [[(self.weights(row,len(row)),self.dy.point(b)) for row,b in layer]
                       for layer in layers]
        self.readout = self.weights(out,len(out)),self.dy.point(bias)

    def real_ranges(self,rect):
        x0,x1,y0,y1 = rect
        prev = [(self.dy.point(x0)[0],self.dy.point(x1)[1]),
                (self.dy.point(y0)[0],self.dy.point(y1)[1])]
        all_ranges = []
        for layer in self.layers:
            entries = [self.activation(self.affine_range(row,b,prev)) for row,b in layer]
            all_ranges.append(entries)
            prev = [interval for interval,_ in entries]
        return all_ranges,magnitude(self.affine_range(*self.readout,prev))

    def network_jets(self,axis,h,ranges,output_value):
        # Order zero for input values is not used in the tanh derivative recurrence.
        u = self.unit
        deriv = ceil(h*u)
        values = [[u,deriv] if i==axis else [u] for i in range(2)]
        dx,dy = [[u],[0]],[[0],[u]]
        for layer,layer_ranges in zip(self.layers,ranges,strict=True):
            new,tx,ty = [],[],[]
            for (weights,_),(interval,sech) in zip(layer,layer_ranges,strict=True):
                v,dv = self.algebra.tanh_jet(self.blend(weights,values),interval,sech)
                new.append(v)
                tx.append(self.algebra.product(dv,self.blend(weights,dx)))
                ty.append(self.algebra.product(dv,self.blend(weights,dy)))
            values,dx,dy = new,tx,ty
        weights,_ = self.readout
        return self.blend(weights,values,output_value),self.blend(weights,dx),self.blend(weights,dy)

    def node_field(self,x,y):
        """Enclose every node operation directly, including both spatial derivatives."""
        d=self.dy
        one,zero=(d.unit,d.unit),(0,0)
        prev=[d.point(x),d.point(y)]
        dx,dy=[one,zero],[zero,one]
        for layer in self.layers:
            new,tx,ty=[],[],[]
            for row,b in layer:
                v=self.activation_engine.activation(self.affine_range(row,b,prev))
                lo,hi=square(v,d)
                dv=(max(0,d.unit-hi),min(d.unit,d.unit-lo))
                new.append(v)
                tx.append(d.mul(dv,self.affine_range(row,zero,dx)))
                ty.append(d.mul(dv,self.affine_range(row,zero,dy)))
            prev,dx,dy=new,tx,ty
        row,b=self.readout
        n=self.affine_range(row,b,prev)
        nx,ny=self.affine_range(row,zero,dx),self.affine_range(row,zero,dy)
        bx,by=x*(1-x),y*(1-y)
        bubble=d.point(bx*by)
        def add(a,b):
            return a[0]+b[0],a[1]+b[1]
        return (d.mul(bubble,n),add(d.mul(d.point((1-2*x)*by),n),d.mul(bubble,nx)),
                add(d.mul(d.point(bx*(1-2*y)),n),d.mul(bubble,ny)))


class DeepIntegral(Integration):
    def __init__(self,case,net,coord,physical_load,*,bits=70,n=6):
        if coord not in ("physical","resistance") or bits<32 or physical_load not in (
                "constant","reciprocal","projected"):
            raise ValueError("Unsupported coordinate, source or precision")
        self.dy=Dyadic(bits)
        self.unit=self.dy.unit
        self.weights_rule=hermite_rule(n)
        if coord=="resistance":
            self.geom=DiffusionCase(mapped(case,case.interface),case.kappa,case.loads)
            coeffs=[metric(case,right) for right in (False,True)]
            r=resistance(case)
            self.slopes=(r,case.kappa*r)
            self.offsets=(Q(0),case.interface*(1-case.kappa))
        else:
            self.geom=case
            coeffs=[(a,a,Q(1)) for a in (Q(1),case.kappa)]
            self.slopes=(Q(1),Q(1))
            self.offsets=(Q(0),Q(0))
        self.coeffs=[tuple(self.dy.point(c) for c in row) for row in coeffs]
        self.jets=LayerJets(self.geom,coeffs,bits,n,NodeTanh(bits),parameters(net),self.weights_rule)
        self.grids,self.xforces,self.yforces={},{},{}
        if physical_load=="reciprocal":
            self.jets.forcing_jet=lambda rect,right,axis: ReciprocalIntegration.forcing_jet(self,rect,right,axis)
            self.force=lambda x,y,right: ReciprocalIntegration.force(self,x,y,right)
        self.queue,self.measured=[],{}
        self.mesh_visits=self.nodes=self.quad_panels=0
        self.mesh_seconds=self.quad_seconds=0.
        self.radius=Q(0)
        for right,(lo,hi) in enumerate(((Q(0),self.geom.interface),(self.geom.interface,Q(1)))):
            self.insert((lo,hi,Q(0),Q(1)),bool(right))

    physical_x=ReciprocalIntegration.physical_x

    def panel(self,rect,right):
        x0,x1,y0,y1=rect
        cx,cy,j=self.coeffs[right]
        xs,ys=self.axis_grid(x0,x1),self.axis_grid(y0,y1)
        d=self.dy
        lo=hi=0
        for x,wx in xs:
            row_lo=row_hi=0
            for y,wy in ys:
                v,vx,vy=self.jets.node_field(x,y)
                xx=d.mul(cx,square(vx,d))
                yy=d.mul(cy,square(vy,d))
                load=d.mul(j,d.mul(self.force(x,y,right),v))
                l,h=d.mul(wy,(xx[0]+yy[0]-2*load[1],xx[1]+yy[1]-2*load[0]))
                row_lo+=l
                row_hi+=h
            l,h=d.mul(wx,(row_lo,row_hi))
            lo+=l
            hi+=h
        self.nodes+=len(xs)*len(ys)
        self.quad_panels+=1
        return lo,hi


def integrate_file(path, targets, cap, seconds):
    """Physical-load widths in one pass. Return the latest completed mesh on timeout."""
    targets=list(map(Q,targets))
    if not targets or min(targets)<=0 or any(a<=b for a,b in zip(targets,targets[1:])) or cap<2 or not 0<seconds<float("inf"):
        raise ValueError("Invalid strictly decreasing targets, cap or time")
    start=perf_counter()
    raw=Path(path).read_bytes()
    obj=json.loads(raw)
    a,k,load=ratio(obj["interface"]),ratio(obj["kappa"]),obj["load"]
    case=DiffusionCase(a,k,projected_modes(a,"constant"))
    hermite_rule.cache_clear()
    clear_caches()
    eng=DeepIntegral(case,obj.get("network",obj),obj.get("coordinate","physical"),load)
    marks=[]
    last=None
    reason="reached"
    while len(marks)<len(targets):
        if last is None or 2*eng.radius<=targets[len(marks)] or len(eng.queue)==cap:
            pair=integral_on_mesh(eng,float("inf") if last is None else start+seconds)
            if pair is None:
                reason="time_budget"
                break
            lo,hi=pair
            last=dict(lower=str(lo),upper=str(hi),width=str(hi-lo),cells=len(eng.queue),
                      point_evaluations=eng.nodes,box_evaluations=eng.mesh_visits,seconds=perf_counter()-start)
            while len(marks)<len(targets) and hi-lo<=targets[len(marks)]:
                marks.append(dict(target=str(targets[len(marks)]),hit=True,**last))
        if len(marks)==len(targets):
            break
        if perf_counter()>=start+seconds or len(eng.queue)>=cap:
            reason="time_budget" if perf_counter()>=start+seconds else "leaf_budget"
            break
        neg,side,rect,axis=heappop(eng.queue)
        eng.radius+=neg
        eng.measured.pop((side,rect),None)
        for child in children(rect,axis):
            eng.insert(child,side)
    for target in targets[len(marks):]:
        marks.append(dict(target=str(target),hit=False,**last))
    return dict(checkpoints=marks,terminal=last,work=dict(seconds=perf_counter()-start,
                cells=len(eng.queue),point_evaluations=eng.nodes,box_evaluations=eng.mesh_visits),
                stop_reason=reason,weights_sha256=sha256(raw).hexdigest(),bits=70)
