"""Replay phase six from frozen bytes. Only --write replaces the saved measurements."""

import argparse
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory

from phase5_certify import certify_file, root_text
from phase5_data import case_from_json, read_network
from phase5_study import read_table, write_table


HERE = Path(__file__).resolve().parent
TARGET = F(1,10**6)
BUDGET = 8192
WORKLOADS = ("centered","spike","manufactured","offcenter")
FILES = ("phase6_results.csv","phase6_fixed.csv","phase6_audit.csv","phase6_matched.csv")


def frozen(stem):
    return HERE/f"phase6_weights_{stem}.json"


def run(label,stem,strategy="adaptive",degree=6,budget=BUDGET,f_width=TARGET):
    row = certify_file(frozen(stem),degree=degree,max_panels=budget,f_width=f_width,strategy=strategy)
    if row["F_width"]!=row["quadrature_width"]+2*row["truncation_radius"]:
        raise ArithmeticError("The numerical and analytic uncertainty must account for the full F width")
    print(f"{label:28} {row['decision']:17} [{row['D']}, {row['U']}] "
          f"{row['panels']} rectangles, {row['nodes']} nodes, {row['seconds']:.2f}s",flush=True)
    return dict(case=label,weights=stem,**row)


def online():
    rows = {}
    for stem in WORKLOADS:
        degree = 3 if stem=="manufactured" else 6
        rows[stem] = run(stem,stem,degree=degree)
    # Same model, factorial comparison of quadrature budget and PDE degree.
    for label,degree,budget in (("coarse_both",3,31),("tight_F_only",3,BUDGET),("tight_C_only",6,31)):
        rows[label] = run(label,"centered",degree=degree,budget=budget)
    for stem in WORKLOADS:
        label = "uniform_"+stem
        rows[label] = run(label,stem,"uniform",3 if stem=="manufactured" else 6)
    return rows


def verify_network(stem):
    net = read_network(frozen(stem))
    init = read_network(HERE/f"phase6_train_initial_{stem}.json")
    assert len(net["W1"])==len(net["W2"])==4
    assert all(net[key]!=init[key] for key in ("W1","W2"))
    # A nonzero determinant certifies distinct nonconstant first-layer features
    # with genuinely different input directions and a shared active output path.
    first = [tuple(map(F,row)) for row in net["W1"]]
    assert any(F(c) and F(row[i]) and F(row[j]) and first[i][0]*first[j][1]!=first[i][1]*first[j][0]
               for c,row in zip(net["w3"],net["W2"]) for i in range(len(first)) for j in range(i))


def match_uniform_widths(rows):
    """Also charge adaptivity for the extra precision from a whole uniform refinement."""
    matches = []
    for stem in WORKLOADS:
        uniform = rows["uniform_"+stem]
        exact_width = F(uniform["F_width"])
        adaptive = run("matched_"+stem,stem,degree=int(uniform["degree"]),f_width=exact_width)
        assert adaptive["weights_sha256"]==uniform["weights_sha256"]
        assert adaptive["decision"]==uniform["decision"] and adaptive["F_width"]<=exact_width
        assert max(adaptive["F_lower"],F(uniform["F_lower"]))<=min(adaptive["F_upper"],F(uniform["F_upper"]))
        matches.append(adaptive)
    return matches


def verify_online(rows):
    for stem,verdict in (("centered","certified"),("offcenter","certified"),
                         ("spike","above_tolerance"),("manufactured","above_tolerance")):
        adaptive,uniform = rows[stem],rows["uniform_"+stem]
        assert adaptive["decision"]==uniform["decision"]==verdict
        assert adaptive["weights_sha256"]==uniform["weights_sha256"]
        assert max(adaptive["F_lower"],uniform["F_lower"])<=min(adaptive["F_upper"],uniform["F_upper"])
        assert all(r["f_target_met"] and r["F_width"]<=TARGET for r in (adaptive,uniform))
    assert rows["offcenter"]["route"]=="two_patch"
    for stem in ("centered","offcenter"):
        verify_network(stem)
    coarse,f,c,both = (rows[k] for k in ("coarse_both","tight_F_only","tight_C_only","centered"))
    assert all(r["decision"]=="undecided" and r["weights_sha256"]==both["weights_sha256"] for r in (coarse,f,c))
    for a,b,quantity in ((coarse,f,"C"),(coarse,c,"F"),(f,both,"F"),(c,both,"C")):
        assert all(a[quantity+key]==b[quantity+key] for key in ("_lower","_upper"))
    threshold = F(3,200)**2
    assert f["upper_sq"]<=threshold and f["upper_sq"]>4*f["lower_sq"]
    assert c["upper_sq"]>threshold
    assert both["F_width"]<coarse["F_width"] and both["C_width"]<coarse["C_width"]


def audit(rows):
    # The online decisions above have already been made for both strategies.
    from phase6_fixed import comparison_rows, spike_floor_sq
    from phase6_manufactured import check_fixture, direct_squared_error
    fp = frozen("manufactured")
    exact_c = check_fixture(case_from_json(fp),read_network(fp))
    m = rows["manufactured"]
    assert m["C_lower"]==exact_c==m["C_upper"]
    panels = 64
    for _ in range(6):
        lo,hi = direct_squared_error(panels)
        if all(r["lower_sq"]<=lo<=hi<=r["upper_sq"] for r in (m,rows["uniform_manufactured"])):
            break
        panels *= 2
    else:
        raise ArithmeticError("Direct gradient enclosure did not verify the online result")
    floor_sq = spike_floor_sq()
    # Reverse triangle inequality: the downward rounded perturbation floor
    # exceeds tolerance plus the upward rounded upper bound on the base error.
    spike_floor = root_text(floor_sq,upward=False)
    assert F(spike_floor)>F(3,200)+F(rows["centered"]["U"])
    independent = [
        dict(case="manufactured",quantity="squared_gradient_error",method="direct_NC7",
             panels_per_material=panels,lower=lo,upper=hi),
        dict(case="manufactured",quantity="compliance",method="exact_polynomial",lower=exact_c,upper=exact_c),
        dict(case="spike_minus_centered",quantity="squared_gradient_perturbation",
             method="cross_section_lower_bound",lower=floor_sq),
    ]
    fixed = comparison_rows(rows)
    assert any(r["case"]=="spike" and r["order"]==16 and r["apparent_decision"]=="certified"
               and not r["fixed_inside_rigorous_F"] for r in fixed)
    return fixed,independent


def check_replay(directory):
    for name in FILES:
        saved,replica = read_table(HERE/name),read_table(directory/name)
        if len(saved)!=len(replica):
            raise ValueError(f"Different row count in {name}")
        for a,b in zip(saved,replica):
            if a.keys()!=b.keys():
                raise ValueError(f"Different columns in {name}")
            for k in a:
                if k=="seconds" or k.endswith("_seconds"):
                    continue
                if name=="phase6_fixed.csv" and k in ("fixed_F","apparent_D","apparent_U"):
                    if a[k] and b[k] and abs(float(a[k])-float(b[k]))<=2e-12:
                        continue
                if a[k]!=b[k]:
                    raise ValueError(f"Replay differs in {name} / {a['case']} / {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="refresh exact results and measured runtimes")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Replay with assertions enabled")
    rows = online()
    verify_online(rows)
    matches = match_uniform_widths(rows)
    fixed,independent = audit(rows)
    with TemporaryDirectory(dir=HERE if args.write else None) as temp:
        directory = Path(temp)
        for name,table in zip(FILES,(list(rows.values()),fixed,independent,matches)):
            write_table(directory/name,table)
        if args.write:
            for name in FILES:
                (directory/name).replace(HERE/name)
        else:
            check_replay(directory)
    print("Verified all frozen fields, both refinements, the independent gradient audit and the quadrature contrast.")


if __name__=="__main__":
    main()
