"""Post-decision verification of the retained fields and separation of the two error budgets."""

from fractions import Fraction as F
from hashlib import sha256
import json

from phase5_certify import certify_file, root_text
from phase7_benchmark import HERE, write_rows
from phase7_fem import audit_field
from phase7_reference import constant_compliance


def audit(protocol,out,rows):
    refs = []
    initial = {r["case"]:r for r in rows if r["round"]==1 and r["route"]=="frozen"}
    for name,a,k in protocol["cases"]:
        online = initial[name]
        lo,hi = constant_compliance(F(a),F(k),terms=2048)
        assert online["C_lower"]<=lo<=hi<=online["C_upper"]
        errlo,errhi = max(F(0),online["F_lower"]+lo),online["F_upper"]+hi
        assert online["lower_sq"]<=errlo<=errhi<=online["upper_sq"]
        refs.append(dict(case=name,field="network",C_reference_lower=lo,C_reference_upper=hi,
                         primal_deficit_lo=lo-online["C_lower"],primal_deficit_hi=hi-online["C_lower"],
                         flux_excess_lo=online["C_upper"]-hi,flux_excess_hi=online["C_upper"]-lo,
                         error_sq_lower=errlo,error_sq_upper=errhi,
                         D=root_text(errlo,upward=False),U=root_text(errhi,upward=True)))
        for r in rows:
            if r["case"]!=name or r["round"]!=1 or r["route"] not in ("fem","matched"):
                continue
            tag = "primary" if r["route"]=="fem" else "matched"
            data = (out/"fields"/f"{name}_{tag}.json").read_bytes()
            assert sha256(data).hexdigest()==r["field_sha256"]
            state = json.loads(data)["field"]
            eta,primal,dual = audit_field(a,k,state)
            assert (eta,primal,dual)==(r["fem_upper_sq"],r["fem_primal_score"],r["fem_dual_energy"])
            assert primal<=lo<=hi<=dual
            ll,uu = lo-primal,hi-primal
            assert uu<=eta
            refs.append(dict(case=name,field="fem_"+tag,C_reference_lower=lo,C_reference_upper=hi,
                             error_sq_lower=ll,error_sq_upper=uu,D=root_text(ll,upward=False),
                             U=root_text(uu,upward=True)))
    write_rows(out/"reference_checks.csv",refs)

    undecided = [name for name,r in initial.items() if r["net_decision"]=="undecided"]
    cases = [(name,out/"weights"/f"{name}.json",protocol["network"],dict(protocol["network"],
              **protocol["diagnostics"])) for name in undecided]
    if not cases:
        fine = protocol["network"]
        cases = [("development_centered",HERE/"phase6_weights_centered.json",
                  dict(fine,degree=3,max_panels=31),fine)]
    diagnostics = []
    for name,path,coarse,fine in cases:
        options = [coarse,dict(fine,degree=coarse["degree"]),dict(coarse,degree=fine["degree"]),fine]
        four = []
        for label,config in zip(("registered","tight_F","tight_C","tight_both"),options):
            r = certify_file(path,**config)
            four.append(r)
            diagnostics.append(dict(case=name,setting=label,**r))
        assert four[0]["decision"]=="undecided"
        assert len({r["weights_sha256"] for r in four})==1
        for i,j,key in ((0,1,"C"),(0,2,"F"),(1,3,"F"),(2,3,"C")):
            assert all(four[i][key+suffix]==four[j][key+suffix] for suffix in ("_lower","_upper"))
        if name in initial:
            assert all(four[0][key]==initial[name][key] for key in ("lower_sq","upper_sq","weights_sha256"))
    write_rows(out/"uncertainty.csv",diagnostics)
