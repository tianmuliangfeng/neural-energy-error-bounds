"""Run all frozen decisions before any independent audit or ordinary quadrature."""

import argparse
import csv
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

from phase5_certify import certify_file, decision


HERE = Path(__file__).resolve().parent
CASES = (
    ("centered","centered",6,1024),
    ("spike","spike",6,224),
    ("manufactured","manufactured",3,1024),
    ("centered_coarse_both","centered",3,22),
    ("centered_tight_F","centered",3,1024),
    ("centered_tight_C","centered",6,22),
    ("offcenter","offcenter",6,1024),
    ("dense","dense",6,1024),
)


def write_table(path,rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def online():
    records = {}
    for label,stem,degree,panels in CASES:
        result = certify_file(HERE/f"phase5_weights_{stem}.json",degree=degree,max_panels=panels)
        records[label] = dict(case=label,**result)
        print(label,result["decision"],result["D"],result["U"],flush=True)
    return records


def audit(records,output):
    from phase5_data import case_from_json,read_network
    from phase5_fixed import run_comparison,spike_network
    from phase5_pde_check import exact_compliance,independent_energy,manufactured
    from reference_2d import energy_bounds

    target = F(3,200)**2
    assert decision(target/4,target) == "certified"
    assert decision(target/4-F(1,10**12),target) == "undecided"
    assert decision(target,2*target) == "undecided"
    assert decision(target+F(1,10**12),2*target) == "above_tolerance"
    for name in ("centered","offcenter","dense"):
        assert records[name]["decision"] == "certified"
    for name in ("spike","manufactured"):
        assert records[name]["decision"] == "above_tolerance"

    loose,fine_f,fine_c,both = (records[k] for k in (
        "centered_coarse_both","centered_tight_F","centered_tight_C","centered"))
    assert all(r["weights_sha256"]==both["weights_sha256"] for r in (loose,fine_f,fine_c))
    assert all(r["decision"]=="undecided" for r in (loose,fine_f,fine_c))
    for a,b,kind in ((loose,fine_f,"C"),(loose,fine_c,"F"),(fine_f,both,"F"),(fine_c,both,"C")):
        assert all(a[f"{kind}_{end}"]==b[f"{kind}_{end}"] for end in ("lower","upper"))
    assert fine_f["upper_sq"]<=target and fine_f["upper_sq"]>4*fine_f["lower_sq"]
    assert fine_c["upper_sq"]>target
    assert both["F_width"]<loose["F_width"] and both["C_width"]<loose["C_width"]
    assert records["offcenter"]["route"] == "two_patch"

    c,n = manufactured()
    file = HERE/"phase5_weights_manufactured.json"
    assert c==case_from_json(file)
    assert all(n[key]==read_network(file)[key] for key in n)
    m = records["manufactured"]
    assert m["C_lower"]==exact_compliance()==m["C_upper"]
    direct_lo,direct_hi = independent_energy(128,order=8)
    assert m["lower_sq"]<=direct_lo<=direct_hi<=m["upper_sq"]
    fourier_lo,fourier_hi = energy_bounds(F(2),"constant")
    assert both["C_lower"]<=fourier_lo<=fourier_hi<=both["C_upper"]
    exact_checks = [
        dict(case="manufactured",quantity="energy_error_squared",method="direct_gradient_NC7",
             lower=direct_lo,upper=direct_hi),
        dict(case="centered",quantity="PDE_compliance",method="independent_Fourier",
             lower=fourier_lo,upper=fourier_hi),
    ]
    write_table(output/"phase5_audit.csv",exact_checks)

    assert spike_network(read_network(HERE/"phase5_weights_centered.json"))==read_network(HERE/"phase5_weights_spike.json")
    fixed = run_comparison(records,output/"phase5_fixed.csv")
    assert any(r["network"]=="spike" and r["order"]==16 and
               r["fixed_decision"]=="apparent_pass" and not r["fixed_inside_rigorous_F"] for r in fixed)
    write_table(output/"phase5_results.csv",list(records.values()))


def compare(saved,replica):
    for name in ("phase5_results.csv","phase5_audit.csv","phase5_fixed.csv"):
        original,rerun = read_table(saved/name),read_table(replica/name)
        if len(original)!=len(rerun):
            raise ValueError(f"Row count differs in {name}")
        for before,now in zip(original,rerun):
            if before.keys()!=now.keys():
                raise ValueError(f"Columns differ in {name}")
            for key in before:
                if key=="seconds" or key.endswith("_seconds"):
                    continue
                if name=="phase5_fixed.csv" and key in ("fixed_F","apparent_D","apparent_U"):
                    # Binary64 diagnostic only. libm may differ in the last few bits.
                    if abs(float(before[key])-float(now[key])) <= 1e-12:
                        continue
                if before[key]!=now[key]:
                    raise ValueError(f"Replay differs in {name}, {key}: {before[key]} vs {now[key]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="record measured rows in the project directory")
    args = parser.parse_args()
    records = online()
    if args.write:
        audit(records,HERE)
    else:
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            audit(records,directory)
            compare(HERE,directory)
    print("Verified the frozen decisions, separate error budgets and independent audits.")
