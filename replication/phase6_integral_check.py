"""Independent node and integral checks for the double-tanh directed quadrature."""

from fractions import Fraction as F
from pathlib import Path

from modal_core import Mode,affine,derivative,moment
from phase5_data import DiffusionCase,read_network,validate_network
from phase5_integral import Dyadic,tanh_bounds
from phase6_integral import NodeModel,NodeTanh,energy_interval


def plus(x,y):
    return x[0]+y[0],x[1]+y[1]


def product(x,y):
    values = [a*b for a in x for b in y]
    return min(values),max(values)


def point(x):
    return x,x


def linear(weights,values,bias=0):
    out = point(F(bias))
    for w,v in zip(weights,values):
        out = plus(out,product(point(F(w)),v))
    return out


def reference_unit(z,zx,zy):
    # Phase-five exponential via adjacent decimals, independently of the
    # base-256 digit products and fixed-point multiplications under test.
    hi_prec = 144
    t = tanh_bounds(z[0],bits=hi_prec)[0],tanh_bounds(z[1],bits=hi_prec)[1]
    q = product(t,t)
    dt = max(F(0),1-q[1]),min(F(1),1-q[0])
    return t,product(dt,zx),product(dt,zy)


def reference_field(net,x,y):
    first = []
    for (u,v),b in zip(net['W1'],net['b1']):
        u,v = F(u),F(v)
        first.append(reference_unit(point(u*x+v*y+F(b)),point(u),point(v)))
    second = []
    for row,b in zip(net['W2'],net['b2']):
        values,gx,gy = zip(*first)
        second.append(reference_unit(linear(row,values,b),linear(row,gx),linear(row,gy)))
    vals,gx,gy = zip(*second)
    n = linear(net['w3'],vals,net['b3'])
    nx,ny = linear(net['w3'],gx),linear(net['w3'],gy)
    bx,by = x*(1-x),y*(1-y)
    return (product(n,point(bx*by)),
            plus(product(n,point((1-2*x)*by)),product(nx,point(bx*by))),
            plus(product(n,point(bx*(1-2*y))),product(ny,point(bx*by))))


def test_points():
    for bits in (16,48,80):
        t = NodeTanh(bits)
        S = 1<<bits
        for m in (0,1,-3,255,256,257,31*S//11,-125*S//16,1000*S):
            a,b = t.point(m)
            l,h = tanh_bounds(F(m,S),bits=bits+64)
            assert F(a,S)<=l<=h<=F(b,S)
    d = Dyadic(80)
    net = read_network(Path(__file__).with_name('phase6_weights_spike.json'))
    model = NodeModel(net,d)
    for x in (F(0),F(11,79),F(127,512),F(1,4),F(129,512),F(1)):
        for y in (F(0),F(1,3),F(1)):
            direct = reference_field(net,x,y)
            for (a,b),(lo,hi) in zip(model.field(x,y),direct):
                assert F(a,d.unit)<=lo<=hi<=F(b,d.unit)


def test_integrals():
    case = DiffusionCase(F(2,5),F(5,2),(Mode((1,2),(-1,3),(2,-1)),))
    # Identical second-layer functions cancel exactly, even with both inputs
    # active. The resulting predictor is B(x)B(y)/2.
    net = dict(architecture='dense_tanh2',W1=[[1,-1],[-2,2]],b1=[0,1],
               W2=[['1/2',1],['1/2',1]],b2=[0,0],w3=['1/4','-1/4'],b3='1/2')
    bubble = (F(0),F(1),F(-1))
    slope = derivative(bubble)
    truth = F(0)
    for lo,hi,k,p in ((F(0),case.interface,1,case.loads[0].left),
                      (case.interface,F(1),case.kappa,case.loads[0].right)):
        width = hi-lo
        X,DX = affine(bubble,lo,width),affine(slope,lo,width)
        truth += k*width*(moment(DX,DX)*moment(bubble,bubble)+moment(X,X)*moment(slope,slope))/4
        truth -= width*moment(p,X)*moment(case.loads[0].y,bubble)
    for strategy in ('adaptive','uniform'):
        result = energy_interval(case,net,strategy=strategy,abs_tol=F(1,10**5),max_panels=128)
        assert result['converged'] and result['lower']<=truth<=result['upper']
        assert result['width']==2*result['truncation_radius']+result['quadrature_width']
        capped = energy_interval(case,net,strategy=strategy,abs_tol=F(1,10**9),max_panels=2)
        assert capped['stop_reason']=='panel_budget' and capped['lower']<=truth<=capped['upper']

    constant = dict(net,w3=[0,0])
    rounded = energy_interval(case,constant,bits=16,abs_tol=F(1,10**12),max_panels=2)
    assert rounded['stop_reason']=='rounding_width' and rounded['lower']<=truth<=rounded['upper']
    for invalid in (dict(net,W2=[[1],[2]]),dict(net,b2=[0]),dict(net,w3=[1]),dict(net,b3=0.5)):
        try:
            validate_network(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid dimensions or a binary float entered a frozen model")


if __name__ == '__main__':
    test_points()
    test_integrals()
    print('Passed digit exponentials, independent double-tanh gradient boxes, both meshes, and budget exits.')
