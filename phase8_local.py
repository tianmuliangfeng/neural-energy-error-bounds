"""Post-decision regional energy errors for constant forcing and a vertical interface."""

from fractions import Fraction as F
from functools import cache
from math import ceil, cos, exp, factorial, floor, pi, sin, sqrt, tanh

from phase5_data import case_from_data, network_from_data
from phase5_integral import Dyadic, _rule
from phase6_integral import NodeModel
from phase6_jets import JetBounds
from phase7_reference import _exp_step
from reference_2d import outward, pi_bounds


ZERO = (F(0), F(0))
ONE = (F(1), F(1))
BITS = 82
ORDER = 12
MODES = 511
FLUX_MODES = 127
HALF_WIDTH = F(1, 16)


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def sub(a, b):
    return a[0]-b[1], a[1]-b[0]


def scale(a, q):
    lo, hi = (a[0]*q, a[1]*q) if q >= 0 else (a[1]*q, a[0]*q)
    return outward(lo, hi)


def mul(a, b):
    corners = [x*y for x in a for y in b]
    return outward(min(corners), max(corners))


def div(a, b):
    if b[0] <= 0:
        raise ArithmeticError("Positive divisor required")
    return mul(a, (1/b[1], 1/b[0]))


@cache
def exponentials(length, cutoff):
    """Outward powers exp(-n*pi*length); array index n includes even modes."""
    step = _exp_step(length) if length else ONE
    powers = [ONE]
    for _ in range(cutoff):
        powers.append(mul(powers[-1], step))
    return powers


def profile(n, k, z, length, t, material, orientation, trace, powers):
    """Return u_n(t) and a*d_x u_n(t); t is measured from the exterior."""
    e = powers[length][n]
    ex = powers[t][n]
    ei = powers[length-t][n]
    part = scale(mul(mul(z, z), z), F(4)/material)
    even = div(part, add(ONE, e))
    odd = div(trace, sub(ONE, mul(e, e)))
    value = add(sub(part, mul(even, add(ex, ei))), mul(odd, sub(ei, mul(e, ex))))
    derivative = add(mul(even, sub(ex, ei)), mul(odd, add(ei, mul(e, ex))))
    return value, scale(mul(k, derivative), orientation*material)


@cache
def reference(alpha, kappa, half_width=HALF_WIDTH, modes=MODES, flux_modes=FLUX_MODES):
    """Integrate the modal reference over three vertical regions without sampling u."""
    if not 0 < half_width < min(alpha, 1-alpha) or not 0 < flux_modes <= modes:
        raise ValueError("Expected two interior cuts and a positive Fourier cutoff")
    pieces = [(alpha, F(1), 1), (1-alpha, kappa, -1)]
    lengths = {F(0), half_width}
    for length, _, _ in pieces:
        lengths.update([length, length-half_width])
    powers = {l: exponentials(l, modes) for l in lengths}
    bulk = [ZERO, ZERO, ZERO]
    surface = [ZERO, ZERO]
    flux = [[], []]
    pi = pi_bounds()
    for n in range(1, modes+1, 2):
        k = scale(pi, n)
        z = div(ONE, k)
        half_tanh, weighted_coth = ZERO, ZERO
        for length, material, _ in pieces:
            e = powers[length][n]
            half_tanh = add(half_tanh, div(sub(ONE, e), add(ONE, e)))
            e2 = mul(e, e)
            weighted_coth = add(weighted_coth, scale(div(add(ONE, e2), sub(ONE, e2)), material))
        z2 = mul(z, z)
        trace = scale(div(mul(mul(z2, z), half_tanh), weighted_coth), 4)
        for side, (length, material, orientation) in enumerate(pieces):
            coords = (F(0), length-half_width, length)
            values = [profile(n, k, z, length, t, material, orientation, trace, powers)
                      for t in coords]
            for j, region in enumerate(((0, 1), (2, 1))[side]):
                # Integrate U''=k² U-4/(a*k) in the distance from exterior.
                flux_diff = scale(sub(values[j+1][1], values[j][1]), F(orientation)/material)
                part = add(flux_diff, scale(z, 4*(coords[j+1]-coords[j])/material))
                bulk[region] = add(bulk[region], scale(mul(mul(z2, z), part), 2))
            if n <= flux_modes:
                value, q = values[1]
                flux[side].append((n, q))
                surface[side] = add(surface[side], scale(mul(q, value), F(1, 2)))
    # 0 <= U_n <= 4/(min(a)*(n*pi)^3) by one-dimensional comparison.
    amin = min(F(1), kappa)
    widths = [alpha-half_width, 2*half_width, 1-alpha-half_width]
    for j, width in enumerate(widths):
        bulk[j] = add(bulk[j], (F(0), 8*width/(3*amin*pi[0]**4*modes**3)))
    tail_flux = []
    for side, (length, material, _) in enumerate(pieces):
        d = min(half_width, length-half_width)
        q1 = powers[length][1][1]
        r = powers[d][1][1]
        first = flux_modes+1
        r_first = mul(powers[d][flux_modes], powers[d][1])[1]
        coef = 8*(1+material/(amin*(1-q1*q1)))
        tail = coef*r_first/(pi[0]**2 * first**2*(1-r))
        tail_flux.append(tail)
        delta = 2*tail/(amin*(first*pi[0])**3)
        surface[side] = add(surface[side], (-delta, delta))
    return bulk, surface, flux, tail_flux


@cache
def sin_pi(t):
    """Outward dyadic sine of an exact rational multiple of pi by alternating Taylor."""
    t %= 2
    if t > 1:
        lo, hi = sin_pi(t-1)
        return -hi, -lo
    if t > F(1, 2):
        return sin_pi(1-t)
    unit = 1 << BITS
    if not t or t == F(1, 2):
        n = unit if t else 0
        return n, n
    lo, hi = pi_bounds()
    # Midpoint error <= |angle rounding| since |cos| <= 1.
    x = F(floor((lo+hi)*t/2*unit), unit)
    error = max(abs(x-lo*t), abs(x-hi*t))
    d = Dyadic(BITS)
    angle = d.point(x)
    x2 = d.mul(angle, angle)
    term = total = angle
    for j in range(1, 17):
        term = d.scale(d.mul(term, x2), -F(1, (2*j)*(2*j+1)))
        total = add(total, term)
    extra = d.scale(d.mul(term, x2), -F(1, 34*35))
    eps = ceil(error*unit)
    return total[0]+min(0, extra[0])-eps, total[1]+max(0, extra[1])+eps


def boundary_pair(network, case, x, modes, tail, coordinate, width=F(1, 10**8)):
    """Enclose int_0^1 a u_x v at an artificial vertical cut."""
    d = Dyadic(BITS)
    model, jets = NodeModel(network, d), JetBounds(case, network, BITS, ORDER)
    nodes, weights, rho = _rule(ORDER)
    if coordinate == "physical":
        s = x
    elif coordinate == "resistance":
        a = case.interface
        s = (min(x, a)+max(F(0), x-a)/case.kappa)/(a+(1-a)/case.kappa)
    else:
        raise ValueError("Unknown coordinate map")
    coefs = [(n, (floor(lo*d.unit), ceil(hi*d.unit))) for n, (lo, hi) in modes]
    pi_hi = pi_bounds()[1]
    growth = [sum(max(abs(lo),abs(hi))*(n*pi_hi)**j for n,(lo,hi) in modes)/factorial(j)
              for j in range(ORDER+1)]
    al = jets.algebra
    def radius(y0, y1):
        h = y1-y0
        ranges = jets.real_ranges((s,s,y0,y1))
        ny = jets.network_jets(1, h, *ranges)[0]
        bx = jets.bubbles(s,s,False)[0]
        by = jets.bubbles(y0,y1,True)[0]
        vjet = al.product(al.product(bx,by),ny)
        qjet = [ceil(d.unit*g*h**j) for j,g in enumerate(growth)]
        majorant = F(al.coefficient(vjet,qjet,ORDER),d.unit)
        return h*rho*majorant
    todo, panels, total_error = [(F(0), F(1))], [], F(0)
    while todo:
        y0,y1 = todo.pop()
        err = radius(y0,y1)
        if 2*err > width*(y1-y0) and len(todo)+len(panels)<1023:
            mid = (y0+y1)/2
            todo.extend(((y0,mid),(mid,y1)))
        else:
            panels.append((y0,y1))
            total_error += err
    samples = {}
    result = (0,0)
    for y0,y1 in panels:
        h = y1-y0
        for t,w in zip(nodes,weights):
            y = y0+h*t
            if y not in samples:
                q = (0,0)
                for n,c in coefs:
                    q = add(q,d.mul(c,sin_pi(n*y)))
                samples[y] = d.mul(q,model.field(s,y)[0])
            result = add(result,d.scale(samples[y],h*w))
    vmax = (abs(F(network['b3']))+sum(abs(F(c)) for c in network['w3']))/16
    err = total_error+vmax*tail
    return (F(result[0],d.unit)-err,F(result[1],d.unit)+err), len(samples)


@cache
def gauss_partition(a, b, panels):
    """Eight-point Gauss-Legendre rule on equal subintervals (diagnostic only)."""
    result = []
    for cell in range(panels):
        l, r = a+(b-a)*cell/panels, a+(b-a)*(cell+1)/panels
        for i in range(1,9):
            z = cos(pi*(i-0.25)/8.5)
            for _ in range(10):
                p, prev = z, 1.0
                for j in range(2,9):
                    p,prev = ((2*j-1)*z*p-(j-1)*prev)/j,p
                dp = 8*(z*p-prev)/(z*z-1)
                new = z-p/dp
                if abs(new-z)<1e-15:
                    break
                z = new
            result.append(((l+r+(r-l)*z)/2,(r-l)/((1-z*z)*dp*dp)))
    return result


@cache
def float_reference(alpha, kappa, half_width, fine):
    """Independent direct gradient quadrature nodes from separated ODEs, in physical x."""
    alpha,kappa,w = map(float,(alpha,kappa,half_width))
    levels, cutoff = (4,127) if fine else (2,63)
    ys = gauss_partition(0.,1.,2*levels)
    modes = []
    for n in range(1,cutoff+1,2):
        k = n*pi
        t = (4/k**3)*(tanh(k*alpha/2)+tanh(k*(1-alpha)/2))
        t /= (1/tanh(k*alpha)+kappa/tanh(k*(1-alpha)))
        modes.append((k,t,[sin(k*y) for y,_ in ys],[cos(k*y) for y,_ in ys]))
    out = []
    segments = [(0.,alpha-w,False,0),(alpha-w,alpha,False,1),
                (alpha,alpha+w,True,1),(alpha+w,1.,True,2)]
    for x0,x1,right,region in segments:
        material, length, orientation = (kappa,1-alpha,-1) if right else (1.,alpha,1)
        for x,wx in gauss_partition(x0,x1,levels):
            t = 1-x if right else x
            ux,uy = [0.]*len(ys),[0.]*len(ys)
            for k,trace,sines,cosines in modes:
                e,ex,ei = exp(-k*length),exp(-k*t),exp(-k*(length-t))
                a,b = (4/(material*k**3))/(1+e),trace/(1-e**2)
                slope = orientation*k*(a*(ex-ei)+b*(ei+e*ex))
                vertical = k*(4/(material*k**3)-a*(ex+ei)+b*(ei-e*ex))
                for j in range(len(ys)):
                    ux[j] += slope*sines[j]
                    uy[j] += vertical*cosines[j]
            out.append((region,material,x,wx,ux,uy))
    return ys,out


def direct_errors(network, case, coordinate, half_width, fine):
    """Integrate a*|grad(u_N)-grad(v)|² directly in binary64; not used for decisions."""
    layers = [([list(map(float,map(F,row))) for row in network[weights]],
               list(map(float,map(F,network[bias])))) for weights,bias in (('W1','b1'),('W2','b2'))]
    output = list(map(float,map(F,network['w3'])))
    bias = float(F(network['b3']))
    ys,profile_data = float_reference(case.interface,case.kappa,half_width,fine)
    alpha,kappa = float(case.interface),float(case.kappa)
    resistance = alpha+(1-alpha)/kappa
    error = [0.,0.,0.]
    for region,material,x,wx,ux,uy in profile_data:
        s = (min(x,alpha)+max(0,x-alpha)/kappa)/resistance if coordinate=='resistance' else x
        sx = 1/(resistance*material) if coordinate=='resistance' else 1.
        bx = s*(1-s)
        for j,(y,wy) in enumerate(ys):
            w1,b1 = layers[0]
            w2,b2 = layers[1]
            hidden = [tanh(b+p*s+q*y) for (p,q),b in zip(w1,b1)]
            hx = [(1-h*h)*p for h,(p,_) in zip(hidden,w1)]
            hy = [(1-h*h)*q for h,(_,q) in zip(hidden,w1)]
            net,ns,ny = bias,0.,0.
            for c,row,b in zip(output,w2,b2):
                h = tanh(b+sum(p*v for p,v in zip(row,hidden)))
                g = c*(1-h*h)
                net += c*h
                ns += g*sum(p*v for p,v in zip(row,hx))
                ny += g*sum(p*v for p,v in zip(row,hy))
            by = y*(1-y)
            dx = sx*((1-2*s)*by*net+bx*by*ns)
            dy = bx*(1-2*y)*net+bx*by*ny
            error[region] += wx*wy*material*((ux[j]-dx)**2+(uy[j]-dy)**2)
    return error


def regional_audit(network, half_width=HALF_WIDTH):
    """Return three certified local squared errors; input is the raw frozen JSON dict."""
    from phase8_cert import strip_integral

    if network.get('load') != 'constant':
        raise ValueError("The reference is for unit constant source")
    case = case_from_data(network)
    payload = network_from_data(network)
    coordinate = network.get('coordinate','physical')
    alpha = case.interface
    cuts = [F(0),alpha-half_width,alpha+half_width,F(1)]
    bulk,surface,flux,tails = reference(alpha,case.kappa,half_width)
    edge, edge_nodes = [ZERO], []
    for i, x in enumerate(cuts[1:-1]):
        mixed, count = boundary_pair(payload,case,x,flux[i],tails[i],coordinate)
        edge.append(sub(surface[i],scale(mixed,2)))
        edge_nodes.append(count)
    edge.append(ZERO)
    coarse,fine = [direct_errors(payload,case,coordinate,half_width,f) for f in (False,True)]
    # Global energy norm of omitted sine modes; applies to any subregion by restriction.
    tail_sq = 8*(alpha+(1-alpha)/case.kappa)/(3*pi_bounds()[0]**4*127**3)
    rows = []
    for j,name in enumerate(('left_interior','interface_strip','right_interior')):
        x0,x1 = cuts[j:j+2]
        result = strip_integral(case,payload,coordinate,x0,x1,f_width=F(1,10**6))
        lo,hi = add(add((result['lower'],result['upper']),bulk[j]), sub(edge[j+1],edge[j]))
        if hi < 0:
            raise ArithmeticError('Empty regional energy interval')
        rows.append(dict(region=name, xlo=x0, xhi=x1, half_width=half_width,
                         lower_sq=max(F(0),lo), upper_sq=hi, modes=MODES, flux_modes=FLUX_MODES,
                         region_F_width=result['upper']-result['lower'], region_F_nodes=result['nodes'],
                         boundary_nodes=sum(edge_nodes[max(0,j-1):j+1]),
                         coarse_direct_sq=coarse[j], fine_direct_sq=fine[j],
                         refinement_delta_sq=abs(fine[j]-coarse[j]), direct_modal_tail_sq=tail_sq))
    return rows


if __name__ == '__main__':
    import json
    from pathlib import Path
    from phase7_reference import constant_compliance

    folder = Path(__file__).resolve().parent
    for name,coord in [('centered','physical'),('offcenter','resistance')]:
        net = json.loads((folder/f'phase6_weights_{name}.json').read_bytes())
        net['coordinate'] = coord
        rows = regional_audit(net)
        case = case_from_data(net)
        bulk = reference(case.interface,case.kappa)[0]
        c = constant_compliance(case.interface,case.kappa,1024)
        assert sum(r[0] for r in bulk) <= c[1] and sum(r[1] for r in bulk) >= c[0]
        print(name,coord)
        for r in rows:
            err = float(r['refinement_delta_sq'])
            norm_tail = sqrt(float(r['direct_modal_tail_sq']))
            lower,upper = map(float,(r['lower_sq'],r['upper_sq']))
            val = sqrt(r['fine_direct_sq'])
            assert max(0,val-norm_tail)**2-err <= upper and (val+norm_tail)**2+err >= lower
            print(r['region'],f'[{lower:.10g}, {upper:.10g}]',f'direct={val**2:.10g}')
