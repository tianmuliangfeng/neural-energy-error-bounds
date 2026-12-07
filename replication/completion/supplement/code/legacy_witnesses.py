"""Reconstruct the legacy non-mirror two-patch witnesses after the official timed run.

Run with --record to create the supplement or --verify to check the filed
coefficients, rederive them in their original order, and compare all affected
cold and batch certificates. Only the fully archived study is an input.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path.insert(0, str(PROJECT))
from completion_benchmark import cases
from completion_load import oscillation, projected_modes
from modal_core import Mode, at, derivative, moment, plus, primitive, scale
from phase5_certify import decision, root_text
from phase5_pde import _geometry


EVIDENCE = HERE.parent / "evidence"
FIELDS = HERE / "legacy_witnesses"
NORM_BITS = 80  # fixed in completion_cert.legacy


def blob(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def verify_hash(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("File differs from archive hash: " + str(path))
    return data


def original_projection(a, k, degree, loads):
    """Forward and backward solve in the unnormalized phase5_pde Gram factors."""
    lift = []
    for m in loads:
        left = scale(primitive(m.left), -a)
        right = plus((at(left, 1),), scale(primitive(m.right), a-1))
        lift.append(Mode(left, right, m.y))
    answers = []
    for dual in (False, True):
        space = _geometry(a, k, degree, dual)
        data = lift if dual else loads
        transformed = []
        for mode, row in zip(space.modes, space._rows, strict=True):
            y = derivative(mode.y) if dual else mode.y
            rhs = sum((a*moment(g.left, mode.left)
                       +(1-a)*moment(g.right, mode.right)/(k if dual else 1))
                      * moment(g.y, y) for g in data)
            rhs = -rhs if dual else rhs
            transformed.append(rhs-sum(l*transformed[j] for j,l in row))
        coef = [v/d for v,d in zip(transformed, space._norms, strict=True)]
        for i in reversed(range(len(coef))):
            for j, value in space._rows[i]:
                coef[j] -= value * coef[i]
        answers.append((space.modes, coef))
    return answers


# Independent field audit. Two-variable monomials use local t in [0,1] and
# physical y; their coefficients do not depend on any finite-element Gram matrix.
def trimmed(poly):
    return {p:c for p,c in poly.items() if c}


def add(p, q, multiple=1):
    out = p.copy()
    for term, c in q.items():
        out[term] = out.get(term, 0) + multiple*c
    return trimmed(out)


def combine(modes, coefficients, side):
    out = {}
    for m,c in zip(modes, coefficients, strict=True):
        if c:
            for i,x in enumerate(getattr(m, side)):
                for j,y in enumerate(m.y):
                    out[i,j] = out.get((i,j),0) + c*x*y
    return trimmed(out)


def diff(poly, axis, physical_width=1):
    if axis == 0:
        return {(i-1,j):c*i/physical_width for (i,j),c in poly.items() if i}
    return {(i,j-1):c*j for (i,j),c in poly.items() if j}


def trace(poly, axis, edge):
    result = {}
    for (i,j),c in poly.items():
        degree,other = (i,j) if axis==0 else (j,i)
        result[other] = result.get(other,0) + c*edge**degree
    return trimmed(result)


def inner(p,q):
    # Integrate in local t and y via the exact monomial antiderivatives.
    return sum((b*c/((i+m+1)*(j+n+1)) for (i,j),b in p.items()
                for (m,n),c in q.items()), F(0))


def pack(poly):
    # Dense row i contains the coefficients of t**i * y**j in ascending j.
    imax=max((i for i,_ in poly),default=0)
    jmax=max((j for _,j in poly),default=0)
    return [[str(poly.get((i,j),0)) for j in range(jmax+1)] for i in range(imax+1)]


def unpack(array):
    if not array or not array[0] or len({len(row) for row in array})!=1:
        raise ValueError("Invalid rectangular monomial coefficient table")
    return trimmed({(i,j):F(c) for i,row in enumerate(array) for j,c in enumerate(row)})


def patch_fields(a, loads, primal, stream):
    boundaries = {}
    patches = []
    for side, width in (("left",a),("right",1-a)):
        z = combine(*primal, side)
        psi = combine(*stream, side)
        f = combine(loads, [F(1)]*len(loads), side)
        # Here the original horizontal lift starts at the *outer left* edge.
        lifting = {(i+1,j):-width*c/(i+1) for (i,j),c in f.items()}
        if side=="right":
            lifting = add(lifting,{(0,j):c for j,c in boundaries.items()})
        else:
            boundaries = trace(lifting,0,1)
        qx = add(lifting, diff(psi,1))
        qy = {p:-c for p,c in diff(psi,0,width).items()}
        patches.append({key:pack(poly) for key,poly in
                        (("temperature",z),("stream",psi),("flux_x",qx),("flux_y",qy),("projected_source",f))})
    return patches


def audit_patches(field, loads):
    a,k=F(field["interface"]),F(field["kappa"])
    patches=field["patches"]
    if len(patches)!=2:
        raise ValueError("Expected exactly two patches")
    primal,dual=F(0),F(0)
    gaps,interface = [],[]
    for index,(side,width,material) in enumerate((("left",a,F(1)),("right",1-a,k))):
        z,psi,qx,qy=(unpack(patches[index][key]) for key in ("temperature","stream","flux_x","flux_y"))
        f=combine(loads,[F(1)]*len(loads),side)
        if unpack(patches[index]["projected_source"])!=f:
            raise ValueError("Stored source coefficients differ from the declared projection")
        if trace(z,0,index) or trace(z,1,0) or trace(z,1,1):
            raise ArithmeticError("Nonzero exterior temperature trace")
        interface.append([trace(p,0,1-index) for p in (z,psi,qx)])
        if add(add(diff(qx,0,width),diff(qy,1)),f):
            raise ArithmeticError("Unbalanced polynomial flux")
        zx,zy=diff(z,0,width),diff(z,1)
        dx,dy=add(qx,zx,-material),add(qy,zy,-material)
        p=width*(2*inner(f,z)-material*(inner(zx,zx)+inner(zy,zy)))
        j=width*(inner(qx,qx)+inner(qy,qy))/material
        primal+=p
        dual+=j
        gaps.append(width*(inner(dx,dx)+inner(dy,dy))/material)
    if interface[0]!=interface[1]:
        raise ArithmeticError("Discontinuous temperature, stream or normal flux")
    if min(gaps)<0 or primal<0 or sum(gaps)!=dual-primal:
        raise ArithmeticError("Exact patch flux gaps differ from J-P")
    return primal,dual,gaps


def create_field(problem,degree,n):
    a,k=F(problem["interface"]),F(problem["kappa"])
    if a==F(1,2) or not 0<a<1 or k<=0:
        raise ValueError("This supplement handles only the non-centred two-patch legacy route")
    loads=projected_modes(a,problem["load"],n)
    z,psi=original_projection(a,k,degree,loads)
    field=dict(schema="legacy_two_patch_rational_v1",interface=str(a),kappa=str(k),
               load=problem["load"],load_degree=n,degree=degree,
               dof_order="phase5_pde._geometry: primal trial_basis then y-outer stream modes, constant removed",
               patch_convention="left, right; row i column j is coefficient of t^i*y^j; t=(x-x0)/width",
               temperature_dofs=list(map(str,z[1])),stream_dofs=list(map(str,psi[1])),
               patches=patch_fields(a,loads,z,psi))
    low,high,gaps=audit_patches(field,loads)
    field.update(C_lower=str(low),C_upper=str(high),local_squared_gaps=list(map(str,gaps)))
    return field


def squared_bounds(fl,fu,cl,cu,delta):
    lo,hi=max(F(0),fl+cl),fu+cu
    if fl>fu or cl>cu or hi<lo:
        raise ArithmeticError("Invalid archived integral or independently reconstructed PDE interval")
    if not delta:
        return lo,hi
    unit=1<<NORM_BITS
    def isqrt_grid(v,up):
        root=isqrt(v.numerator*unit**2//v.denominator)
        return F(root+int(up and root**2*v.denominator<v.numerator*unit**2),unit)
    return max(0,isqrt_grid(lo,False)-delta)**2,(isqrt_grid(hi,True)+delta)**2


def check_net(net,field,tolerance):
    n=field["load_degree"]
    a,k=F(field["interface"]),F(field["kappa"])
    delta=oscillation(a,k,field["load"],n)
    if (F(net["interface"]),F(net["kappa"]),net["load"],F(net["tolerance"]))!=(
            a,k,field["load"],tolerance):
        raise ValueError("Witness geometry, tolerance, or source differs from the certificate")
    p,j=F(field["C_lower"]),F(field["C_upper"])
    if (F(net["C_lower"]),F(net["C_upper"]),F(net["oscillation"]))!=(p,j,delta):
        raise ArithmeticError("Filed primal or dual energy differs from legacy certificate")
    if (net["primal_dofs"],net["flux_dofs"])!=(len(field["temperature_dofs"]),len(field["stream_dofs"])):
        raise ArithmeticError("Legacy basis sizes differ")
    fl,fu=F(net["F_lower"]),F(net["F_upper"])
    lo,hi=squared_bounds(fl,fu,p,j,delta)
    if (lo,hi,decision(lo,hi,tolerance),root_text(lo,upward=False),root_text(hi,upward=True))!=(
            F(net["lower_sq"]),F(net["upper_sq"]),net["decision"],net["D"],net["U"]):
        raise ArithmeticError("Reintegrated witness fails original squared bounds or decision")


def build(*,verify):
    receipt_path=EVIDENCE/"receipt.json"
    receipt=json.loads(receipt_path.read_bytes())
    seal=HERE.parent/"lock.json"
    lock=json.loads(verify_hash(seal,receipt["lock_sha256"]))
    protocol=json.loads(verify_hash(HERE.parent/"protocol.json",lock["sources"]["completion/protocol.json"]))
    hashes=receipt["files"]
    read=lambda relative: json.loads(verify_hash(EVIDENCE/relative,hashes[relative]))
    tolerance=F(protocol["tolerance"])
    named={name:dict(interface=a,kappa=k,load=load) for name,a,k,load in cases(protocol)}
    problems={}
    for name,expected in named.items():
        problem=read("problems/"+name+".json")
        if problem!=expected:
            raise ValueError("Problem differs from the sealed protocol")
        problems[name]=problem
    field_files={}
    checked_weights={}
    findings=[]
    seen_cold=Counter()
    seen_batch=Counter()
    for rel in sorted(hashes):
        if not (rel.startswith(("cold/","batch/")) and rel.endswith(".json")):
            continue
        block=read(rel)
        route_group=rel.split("/")[0]
        for ix,row in enumerate(block["requests"]):
            if row["route"]!="legacy":
                continue
            name,c=row["case"],row["coordinate"]
            if route_group=="cold":
                seen_cold[name,c,block["round"]]+=1
            else:
                seen_batch[name,c,block["round"]]+=1
            if "net" not in row:
                if route_group!="batch" or not row["reused_field"]:
                    raise ValueError("Missing legacy certificate outside a cached delivery")
                continue
            net=row["net"]
            d=protocol["legacy_options"]["legacy_degree"]
            n=net["load_degree"]
            if net["engine"]!="legacy" or net["degrees"]!=[d,d] or n!=protocol["legacy_options"]["load_degree"]:
                raise ValueError("Legacy witness uses unregistered projection settings")
            if net["coordinate"]!=c:
                raise ValueError("Wrong predictor coordinate")
            wpath="weights/"+name+"_"+c+".json"
            if wpath not in checked_weights:
                verify_hash(EVIDENCE/wpath,hashes[wpath])
                checked_weights[wpath]=hashes[wpath]
            if net["weights_sha256"]!=checked_weights[wpath]:
                raise ValueError("Predictor hash differs")
            problem=problems[name]
            field_name=f"{name}_p{d}_n{n}.json"
            if field_name not in field_files:
                actual=create_field(problem,d,n)
                if verify:
                    saved=json.loads((FIELDS/field_name).read_bytes())
                    loads=projected_modes(F(problem["interface"]),problem["load"],n)
                    p,j,gaps=audit_patches(saved,loads)
                    if (str(p),str(j),list(map(str,gaps)))!=(
                            saved["C_lower"],saved["C_upper"],saved["local_squared_gaps"]):
                        raise ArithmeticError("Independent monomial audit of filed polynomials failed")
                    if saved!=actual:
                        raise ValueError("Archived coefficients differ from the recovered legacy projection")
                field_files[field_name]=actual
            check_net(net,field_files[field_name],tolerance)
            findings.append(dict(trial_file=rel,request_index=ix,case=name,coordinate=c,
                                 weight_sha256=net["weights_sha256"],field=field_name,
                                 D=net["D"],U=net["U"],decision=net["decision"]))
    want={(name,c,i) for name in problems for c in protocol["coordinates"] for i in range(1,protocol["rounds"]+1)}
    if set(seen_cold)!=want or set(seen_batch)!=want or any(n!=1 for n in [*seen_cold.values(),*seen_batch.values()]):
        raise ValueError("Missing or duplicated cold/batch legacy requests")
    index=dict(schema="legacy_witness_supplement_v1",provenance="post-study reconstruction outside primary timings",
               archive_receipt_sha256=sha256(receipt_path.read_bytes()).hexdigest(),
               checked_network_certificates=len(findings),cached_deliveries=len(seen_cold)+len(seen_batch)-len(findings),
               distinct_witnesses=len(field_files),fields={name:sha256(blob(f)).hexdigest()
                                                          for name,f in sorted(field_files.items())},
               certificates=findings)
    return {**field_files,"index.json":index}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--record",action="store_true",help="create a fresh post-study evidence directory")
    flags.add_argument("--verify",action="store_true",help="read, reintegrate and rederive the archived coefficients")
    args=parser.parse_args()
    start=perf_counter()
    if args.record and FIELDS.exists():
        raise FileExistsError("Legacy supplement already exists; use --verify")
    obj=build(verify=args.verify)
    if args.record:
        with TemporaryDirectory(dir=HERE) as tmp:
            dest=Path(tmp)/"legacy_witnesses"
            dest.mkdir()
            for filename,data in obj.items():
                (dest/filename).write_bytes(blob(data))
            dest.rename(FIELDS)
    else:
        if {p.name for p in FIELDS.iterdir()}!=set(obj):
            raise ValueError("Unexpected or missing supplement file")
        for filename,data in obj.items():
            if (FIELDS/filename).read_bytes()!=blob(data):
                raise ValueError("Supplement byte mismatch: "+filename)
    index=obj["index.json"]
    print(f"{index['distinct_witnesses']} exact legacy witnesses, "
          f"{index['checked_network_certificates']} matching network certificates, "
          f"{index['cached_deliveries']} cached deliveries; {perf_counter()-start:.3f} seconds.")


if __name__=="__main__":
    main()
