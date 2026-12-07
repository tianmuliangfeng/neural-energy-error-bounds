"""Summarize paired cold requests. Successful-only matches have an explicit denominator."""

import csv
from fractions import Fraction
from math import fsum, isfinite
from pathlib import Path
from statistics import median


def flag(value):
    if value in (True,"True","true",1,"1"):
        return True
    if value in (False,"False","false",0,"0"):
        return False
    raise ValueError(f"Unknown benchmark flag: {value!r}")


def seconds(row,key):
    t = float(row.get(key) or 0)
    if t<0 or not isfinite(t) or (key=="seconds" and t==0):
        raise ValueError(f"Invalid measured {key}")
    return t


def stable(group,key):
    first = group[0].get(key,"")
    if any(r.get(key,"")!=first for r in group):
        raise ValueError(f"Non-reproducible {key} for {group[0]['case']} / {group[0]['route']}")
    return first


def cheaper(net,fem,comparable):
    if not comparable:
        return ""
    return "network_route" if net<fem else "fem" if fem<net else "tie"


def write_rows(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        fields = list(dict.fromkeys(key for r in rows for key in r))
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(run_rows,out_dir):
    """Write case and batch CSVs from records or DictReader rows; exclude no primary case."""
    data = {}
    for row in run_rows:
        key = (row["case"],row["route"],int(row["round"]))
        if key in data or key[1] not in ("frozen","fresh","fem","matched"):
            raise ValueError(f"Invalid or duplicate timed entry {key}")
        data[key] = row
    if not data:
        raise ValueError("No benchmark rows")
    rounds = sorted({n for _,_,n in data})
    if rounds!=list(range(1,len(rounds)+1)):
        raise ValueError("Benchmark rounds must be consecutive and start at one")
    cases = sorted({case for case,_,_ in data})

    def group(case,route):
        return [data[case,route,n] for n in rounds]

    summaries = []
    certified = []
    for case in cases:
        frozen,fresh,fem = (group(case,k) for k in ("frozen","fresh","fem"))
        passed = stable(frozen,"net_decision")=="certified"
        common_target = Fraction(stable(fem,"target_sq"))
        if passed:
            certified.append(case)
        if any(((case,"matched",n) in data)!=passed for n in rounds):
            raise ValueError(f"Matched FEM requests must cover exactly the certified networks: {case}")
        lower_sq = stable(frozen,"net_lower_sq" if "net_lower_sq" in frozen[0] else "lower_sq")
        upper_sq = stable(frozen,"net_upper_sq" if "net_upper_sq" in frozen[0] else "upper_sq")
        result = dict(case=case,interface=stable(frozen,"interface"),kappa=stable(frozen,"kappa"),
                      rounds=len(rounds),net_decision=stable(frozen,"net_decision"),net_certified=passed,
                      common_target_sq=common_target,net_lower_sq=lower_sq,net_upper_sq=upper_sq)
        for key in ("D","U","F_width","C_width","nodes","panels"):
            result[key] = stable(frozen,key)
            if stable(fresh,key)!=result[key]:
                raise ValueError(f"Fresh and frozen predictions disagree in {key}: {case}")
        # If squared endpoints are absent, this proves only what the rounded U proves.
        upper = Fraction(upper_sq) if upper_sq!="" else Fraction(result["U"])**2
        result["absolute_upper_proves_target"] = upper<=common_target
        result["U_over_D_outward"] = Fraction(result["U"])/Fraction(result["D"]) if Fraction(result["D"]) else ""
        result["fem_delivered"] = flag(stable(fem,"delivered"))
        for key in ("fem_U","fem_primal_dofs","fem_flux_dofs","fem_cells"):
            result[key] = stable(fem,key)
        result["fem_seconds"] = median(seconds(r,"seconds") for r in fem)
        for route,rows in (("frozen",frozen),("fresh",fresh)):
            if stable(rows,"net_decision")!=result["net_decision"]:
                raise ValueError(f"Retraining changed the certification outcome for {case}")
            result[route+"_delivered"] = flag(stable(rows,"delivered"))
            result[route+"_used_fallback"] = flag(stable(rows,"used_fallback"))
            for key in ("seconds","training_seconds","cert_seconds","fem_seconds"):
                result[route+"_"+key] = median(seconds(r,key) for r in rows)
            comparable = result["fem_delivered"] and result[route+"_delivered"]
            result["fem_over_"+route] = result["fem_seconds"]/result[route+"_seconds"] if comparable else ""
            result[route+"_versus_fem"] = cheaper(result[route+"_seconds"],result["fem_seconds"],comparable)
        for key in ("target_sq","fem_delivered","fem_seconds","fem_U","fem_primal_dofs","fem_flux_dofs",
                    "fem_cells","fem_over_frozen","fem_over_fresh"):
            result["matched_"+key] = ""
        for route in ("frozen","fresh"):
            result[route+"_versus_matched_fem"] = ""
        if passed:
            matched = group(case,"matched")
            matched_target = Fraction(stable(matched,"target_sq"))
            if upper_sq!="" and matched_target!=Fraction(upper_sq):
                raise ValueError(f"Matched FEM must receive the exact network upper squared endpoint: {case}")
            mt = median(seconds(r,"seconds") for r in matched)
            ok = flag(stable(matched,"delivered"))
            result.update(matched_target_sq=matched_target,matched_fem_delivered=ok,matched_fem_seconds=mt)
            for key in ("fem_U","fem_primal_dofs","fem_flux_dofs","fem_cells"):
                result["matched_"+key] = stable(matched,key)
            for route in ("frozen","fresh"):
                comparable = ok and result[route+"_delivered"]
                result["matched_fem_over_"+route] = mt/result[route+"_seconds"] if comparable else ""
                result[route+"_versus_matched_fem"] = cheaper(result[route+"_seconds"],mt,comparable)
        summaries.append(result)

    batches = []
    for comparison,selected,baseline in (("common_absolute_all",cases,"fem"),("matched_certified_only",certified,"matched")):
        for route in ("frozen","fresh"):
            selected_rows = [r for r in summaries if r["case"] in selected]
            row = dict(comparison=comparison,route=route,total_cases=len(cases),cases=len(selected),rounds=len(rounds),
                       network_certified_cases=sum(r["net_certified"] for r in selected_rows),
                       absolute_upper_proved_cases=sum(r["absolute_upper_proves_target"] for r in selected_rows),
                       delivered_cases=sum(r[route+"_delivered"] for r in selected_rows),
                       fallback_cases=sum(r[route+"_used_fallback"] for r in selected_rows))
            row["network_certified_rate"] = Fraction(row["network_certified_cases"],len(selected)) if selected else ""
            delivered_key = "fem_delivered" if baseline=="fem" else "matched_fem_delivered"
            row["baseline_delivered_cases"] = sum(r[delivered_key] for r in selected_rows)
            winner_key = route+("_versus_fem" if baseline=="fem" else "_versus_matched_fem")
            comparable = sum(bool(r[winner_key]) for r in selected_rows)
            wins = sum(r[winner_key]=="network_route" for r in selected_rows)
            row.update(comparable_cases=comparable,network_route_faster_cases=wins,
                       fem_faster_cases=sum(r[winner_key]=="fem" for r in selected_rows),
                       tied_cases=sum(r[winner_key]=="tie" for r in selected_rows),
                       network_route_win_share=Fraction(wins,comparable) if comparable else "")
            # Compare complete per-round batches. The medians of their component
            # timings can occur in different rounds and should not be added.
            for label,method,key in (("route",route,"seconds"),("fem",baseline,"seconds"),
                                     ("train",route,"training_seconds"),("cert",route,"cert_seconds"),
                                     ("fallback",route,"fem_seconds")):
                complete = [fsum(seconds(data[c,method,n],key) for c in selected) for n in rounds]
                row[label+"_median_batch_seconds"] = median(complete) if selected else ""
                if label in ("route","fem"):
                    for n,t in zip(rounds,complete):
                        row[f"{label}_round_{n}_seconds"] = t if selected else ""
            comparable_batch = bool(selected) and comparable==len(selected)
            a,b = row["route_median_batch_seconds"],row["fem_median_batch_seconds"]
            row["fem_over_network_route"] = b/a if comparable_batch else ""
            row["batch_winner"] = cheaper(a,b,comparable_batch)
            batches.append(row)

    target = Path(out_dir)
    target.mkdir(parents=True,exist_ok=True)
    write_rows(target/"case_summary.csv",summaries)
    write_rows(target/"batch_summary.csv",batches)
