"""Reproduce the phase-eight archived results and their two reader-facing tables."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from phase5_certify import root_text
from phase7_benchmark import write_rows
from phase8_regions_summary import summarize
from phase8_reproduce import ARCHIVE, LOCK, ROOT, locked_inputs, read_csv, verify


def report_tables(directory):
    requests = read_csv(ARCHIVE/"requests.csv")
    fem = read_csv(ARCHIVE/"fem.csv")
    direct = {r["case"]:r for r in fem if r["kind"]=="direct"}
    matched = {(r["case"],r["training"],r["coordinate"]):r for r in fem if r["kind"]=="matched"}
    group = {(r["case"],r["training"],r["coordinate"],r["route"]):r for r in requests}
    regions = summarize(read_csv(ARCHIVE/"regional_audit.csv"))
    if len(regions)!=36:
        raise ValueError("Missing regional paired comparisons")
    write_rows(directory/"region_comparisons.csv",regions)
    rows = []
    for (case,t,c,route),r in group.items():
        if route!="frozen":
            continue
        fresh = group[case,t,c,"fresh"]
        pair = matched.get((case,t,c),{})
        trace = json.loads((ARCHIVE/"training"/Path(r["weight_file"]).name).read_bytes())
        last_calls = trace["deep_history"][-2]["evaluation"] if t=="improved" else 129
        row = dict(case=case,alpha=r["interface"],kappa=r["kappa"],training=t,coordinate=c,
                   decision=r["decision"],D=r["D"],U=r["U"],lower_sq=r["lower_sq"],upper_sq=r["upper_sq"],
                   F_width=r["F_width"],C_width=r["C_width"],nodes=r["nodes"],panels=r["panels"],
                   deep_coarse_evaluations=last_calls,training_and_freeze_seconds=fresh["training_seconds"],
                   frozen_cert_seconds=r["cert_seconds"],frozen_fallback_seconds=r["fallback_seconds"],
                   fresh_cert_seconds=fresh["cert_seconds"],fresh_fallback_seconds=fresh["fallback_seconds"],
                   frozen_delivery_seconds=r["seconds"],fresh_delivery_seconds=fresh["seconds"],
                   direct_fem_seconds=direct[case]["seconds"],direct_fem_U=direct[case]["fem_U"],
                   direct_fem_dofs=direct[case]["fem_primal_dofs"],delivered_frozen=r["delivered"],
                   delivered_fresh=fresh["delivered"],matched_target_sq=pair.get("fem_target_sq",""),
                   matched_fem_seconds=pair.get("seconds",""),matched_decision=pair.get("fem_decision",""),
                   matched_fem_U=pair.get("fem_U",""),weight_file=r["weight_file"])
        if c=="resistance":
            baseline = group[case,t,"physical","frozen"]
            row["delta_sq_lower"] = F(r["F_lower"])-F(baseline["F_upper"])
            row["delta_sq_upper"] = F(r["F_upper"])-F(baseline["F_lower"])
            if F(baseline["lower_sq"])>0:
                ratio_sq = F(r["upper_sq"])/F(baseline["lower_sq"])
                row["energy_reduction_fraction_lower"] = 1-F(root_text(ratio_sq,upward=True))
        rows.append(row)
    write_rows(directory/"case_costs.csv",rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--retrain",action="store_true",help="also reproduce all training weights and traces")
    mode.add_argument("--write-tables",action="store_true",help="materialize the post-decision tables")
    args = p.parse_args()
    if args.write_tables:
        report_tables(ROOT)
        return
    if not __debug__ or json.loads(LOCK.read_bytes())["causal_inputs"]!=locked_inputs():
        raise RuntimeError("Enable assertions and restore the preregistered sources")
    verify(json.loads((ROOT/"protocol.json").read_bytes()),args.retrain)
    with TemporaryDirectory() as work:
        path = Path(work)
        report_tables(path)
        for filename in ("case_costs.csv","region_comparisons.csv"):
            if (path/filename).read_bytes()!=(ROOT/filename).read_bytes():
                raise ValueError(f"Different reported table {filename}")
    from phase8_direct_refinement import verify as verify_direct
    supplemental = verify_direct(ROOT,recompute=True)
    inside = sum(r["inside_certified_interval"]=="True" for r in supplemental)
    print(f"Verified 24 case-cost records, 36 regional contrasts and {inside}/72 "
          "refined direct-gradient comparisons inside their certified intervals.",flush=True)


if __name__=="__main__":
    main()
