"""Post-decision regional, global, and one-envelope-at-a-time checks."""
from fractions import Fraction as F
import json

from phase5_certify import decision
from phase7_benchmark import write_rows
from phase7_fem import audit_field
from phase7_reference import constant_compliance
from phase8_cert import certify_file
from phase8_experiment import CERT_KEYS


def eq(left, right):
    return str(left) == str(right)


def audit(protocol,out,rows,fem,destination, *, recertify):
    from phase8_local import regional_audit
    global_rows, region_rows, diagnostics = [], [], []
    for case,a,k in protocol["cases"]:
        lo,hi = constant_compliance(a,k,terms=2048)
        networks = [r for r in rows if r["case"] == case and r["route"] == "frozen"]
        if len(networks) != 4:
            raise RuntimeError("Four frozen fields per case are required")
        for r in networks:
            path = out/r["weight_file"]
            payload = json.loads(path.read_bytes())
            tag = dict(case=case,coordinate=r["coordinate"],training=r["training"])
            if recertify:
                check = certify_file(path,**protocol["network"])
                if not all(eq(r[key],check[key]) for key in CERT_KEYS):
                    raise ValueError(f"Different certificate for {path.name}")
            lower = max(F(0),F(r["F_lower"])+lo)
            upper = F(r["F_upper"])+hi
            if not (F(r["C_lower"])<=lo<=hi<=F(r["C_upper"]) and
                    F(r["lower_sq"])<=lower<=upper<=F(r["upper_sq"])):
                raise ArithmeticError("Independent Fourier compliance missed online bounds")
            if decision(F(r["lower_sq"]),F(r["upper_sq"]),F(protocol["absolute_tolerance"])) != r["decision"]:
                raise ArithmeticError("Archived decision disagrees with exact thresholds")
            global_rows.append(dict(**tag,C_ref_lower=lo,C_ref_upper=hi,lower_sq=lower,upper_sq=upper))
            regions = regional_audit(payload)
            if len(regions)!=3 or any(not 0<=z["lower_sq"]<=z["upper_sq"] for z in regions):
                raise ArithmeticError("Invalid regional enclosures")
            if sum(z["lower_sq"] for z in regions)>upper or sum(z["upper_sq"] for z in regions)<lower:
                raise ArithmeticError("Regional squared errors inconsistent with global error")
            region_rows.extend(dict(z,**tag) for z in regions)
            if r["decision"] == "undecided":
                fine = protocol["diagnostics"]
                settings = (("tight_F",{"f_width":fine["f_width"],"max_panels":fine["max_panels"]}),
                            ("tight_C",{"degree":fine["degree"]}),("tight_both",fine))
                diagnostics.append(dict(**tag,setting="registered",seconds=r["cert_seconds"],
                                        **{key:r[key] for key in CERT_KEYS}))
                for setting,adjustment in settings:
                    check = certify_file(path,**dict(protocol["network"],**adjustment))
                    if check["weights_sha256"]!=r["weights_sha256"]:
                        raise RuntimeError("Diagnostic used another predictor")
                    unchanged = {"tight_F":["C"],"tight_C":["F"],"tight_both":[]}[setting]
                    if any(not eq(check[name+s],r[name+s]) for name in unchanged for s in ("_lower","_upper")):
                        raise ArithmeticError("Unmodified enclosure changed")
                    diagnostics.append(dict(**tag,setting=setting,seconds=check["seconds"],
                                            **{key:check[key] for key in CERT_KEYS}))
        fields = [r for r in fem if r["case"] == case]
        for field in fields:
            raw = json.loads((out/field["fem_file"]).read_bytes())
            eta,primal,dual = audit_field(a,k,raw["field"])
            if (eta != F(field["fem_upper_sq"]) or eta != F(raw["upper_sq"]) or not primal<=lo<=hi<=dual
                    or (eta<=F(raw["target_sq"])) != (field["fem_decision"]=="certified")):
                raise ArithmeticError("Finite-element field failed independent verification")
            if field["kind"]=="matched":
                owner = next(r for r in networks if all(r[x]==field[x] for x in ("training","coordinate")))
                if owner["decision"]!="certified" or F(raw["target_sq"])!=F(owner["upper_sq"]):
                    raise ValueError("Mismatched exact paired target")
            global_rows.append(dict(case=case,coordinate=field["coordinate"],training=field["training"],
                                    field=field["kind"],C_ref_lower=lo,C_ref_upper=hi,
                                    lower_sq=lo-primal,upper_sq=hi-primal))
        print(f"Post-decision checks {case}: four regional audits and {len(fields)} FEM fields.",flush=True)
    if diagnostics:
        write_rows(destination/"diagnostics.csv",diagnostics)
    else:
        (destination/"diagnostics.csv").write_text("case,coordinate,training,setting,seconds\n",encoding="utf-8")
    write_rows(destination/"global_audit.csv",global_rows)
    write_rows(destination/"regional_audit.csv",region_rows)
