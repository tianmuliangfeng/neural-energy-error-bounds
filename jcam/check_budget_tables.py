"""Regenerate the matched-budget tables from the archived worker receipts."""
import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("grundler", "hermite")
TARGETS = ("1/8", "1/64", "1/1000", "1/10000")
LABELS = ("$1/8$", "$1/64$", "$10^{-3}$", "$10^{-4}$")
PARENTS = ("a0_k1_constant_resistance", "a1_k2_reciprocal_physical")


def read_json(path):
    return json.loads(path.read_bytes())


def protocol_directory(ext):
    directory = ext / "protocols"
    return directory if directory.is_dir() else ext


def read_sweeps(folder, files, cases, targets, prefix="", protocol_hash=None):
    result = {}
    for case, weight_hash in cases.items():
        for method in METHODS:
            name = f"{prefix}{case}_{method}.json"
            data = (folder / "observations" / name).read_bytes()
            if sha256(data).hexdigest() != files[name]:
                raise ValueError(f"Receipt digest mismatch: {name}")
            receipt = json.loads(data)
            assert (receipt["case"], receipt["method"], receipt["weight_sha256"]) == (case, method, weight_hash)
            if protocol_hash is not None:
                assert receipt["protocol_sha256"] == protocol_hash
            rows = receipt["rows"]
            assert tuple(r["target"] for r in rows) == tuple(targets)
            for row in rows:
                width = Fraction(row["upper"]) - Fraction(row["lower"])
                assert 0 <= width == Fraction(row["width"])
                assert row["status"] in ("reached", "leaf_budget", "time_budget")
                assert (row["status"] == "reached") == (width <= Fraction(row["target"]))
            result[case, method] = receipt
    return result


def read_posthoc(ext, study):
    protocol = protocol_directory(ext) / f"{study}_protocol.json"
    spec = read_json(protocol)
    audit = read_json(ext / study / "audit.json")
    protocol_hash = sha256(protocol.read_bytes()).hexdigest()
    assert audit["protocol_sha256"] == protocol_hash
    return spec, read_sweeps(ext / study, audit["output_sha256"], spec["cases"],
                             spec["targets"], protocol_hash=protocol_hash)


def count_hits(receipts, cases, index, method):
    hits = sum(receipts[case, method]["rows"][index]["status"] == "reached" for case in cases)
    return f"{hits}/{len(cases)}"


def tabular_macro(name, rows):
    return "\\newcommand{\\" + name + "}{%\n" + "".join(" & ".join(row) + r" \\" + "\n" for row in rows) + "}\n"


def format_width(row):
    value = Fraction(row["width"])
    return f"{Decimal(value.numerator)/Decimal(value.denominator):.6f}"


def render(project):
    ext = project / "external_comparison"
    protocol = read_json(protocol_directory(ext) / "protocol.json")
    inputs = protocol["frozen_inputs"]
    assert tuple(protocol["thresholds_full_width"]) == TARGETS
    assert (protocol["leaf_cap"], protocol["seconds_per_method_per_weight"]) == (2048, 15)
    weights = {name: meta["sha256"] for name, meta in inputs.items()}
    primary = read_sweeps(ext, read_json(ext / "results/audit.json")["receipt_sha256"],
                          weights, TARGETS, prefix="r1_")
    trained = [case for case in weights if inputs[case]["cohort"] == "trained"]
    stress = [case for case in weights if inputs[case]["cohort"] == "stress"]
    assert (len(trained), len(stress)) == (24, 6)
    for case in weights:
        for row in primary[case, "grundler"]["rows"][2:]:
            assert (row["status"], row["cells"]) == ("leaf_budget", protocol["leaf_cap"])
    times = [primary[case, "grundler"]["rows"][-1]["elapsed_seconds"] for case in stress]
    assert max(times) < 0.035 * protocol["seconds_per_method_per_weight"]

    old_spec, old = read_posthoc(ext, "extra_budget")
    new_spec, new = read_posthoc(ext, "revision_budget")
    original, added = old_spec["cases"], new_spec["cases"]
    for spec in (old_spec, new_spec):
        assert tuple(spec["targets"]) == TARGETS
        assert (spec["leaf_guard"], spec["seconds_per_sweep"]) == (131072, 15)
    assert not original.keys() & added.keys()
    assert original | added == weights and (len(original), len(added)) == (4, 26)
    combined = old | new
    primary_rows, raised_rows = [], []
    for i, label in enumerate(LABELS):
        primary_rows.append([label] + [count_hits(primary, group, i, method)
                            for group in (trained, stress) for method in METHODS])
        raised_rows.append([label] + [count_hits(combined, group, i, method)
                           for group in (original, added, weights) for method in METHODS])

    stress_rows = []
    for parent, label in zip(PARENTS, ("Constant, $s$", "Reciprocal, $x$")):
        case = parent + "__wide_steep"
        for study in (primary, old):
            reached, later, last = study[case, "hermite"]["rows"][1:]
            assert reached["status"] == "reached"
            for row in (later, last):
                assert row["status"] == "time_budget"
                assert all(row[k] == reached[k] for k in ("lower", "upper", "certificate_cells"))
                assert row["cells"] > row["certificate_cells"]
        stress_rows.append([label] + [format_width(old[case, method]["rows"][-1]) for method in METHODS])

    end_counts = [Counter(combined[case, method]["rows"][-1]["status"] for case in weights)
                  for method in METHODS]
    end_rows = [[key] + [str(counts[status]) for counts in end_counts]
                for key, status in (("Leaf ceiling", "leaf_budget"),
                                    ("Time limit", "time_budget"))]

    tight_spec, tight = read_posthoc(ext, "tight_pairs")
    assert (tuple(tight_spec["targets"]), tight_spec["leaf_guard"], tight_spec["seconds_per_sweep"]) == (
        TARGETS[:3], 524288, 60)
    tight_rows, ratios, cold_ratios = [], [], []
    for parent, label in zip(PARENTS, ("Constant, $s$", "Reciprocal, $x$")):
        public, hermite = [tight[parent, method] for method in METHODS]
        ratios.append(public["rows"][-1]["elapsed_seconds"] / hermite["rows"][-1]["elapsed_seconds"])
        cold_ratios.append(public["cold_sweep_seconds"] / hermite["cold_sweep_seconds"])
        for receipt, method_name in zip((public, hermite), ("Public", "Hermite")):
            row = receipt["rows"][-1]
            assert all(r["status"] == "reached" for r in receipt["rows"])
            tight_rows.append([label if method_name == "Public" else "", method_name,
                               f"{row['box_evals']:,}", f"{row['point_evals']:,}",
                               f"{row['elapsed_seconds']:.3f}", f"{receipt['cold_sweep_seconds']:.3f}"])

    return "".join([
        "% Generated from archived receipts by check_budget_tables.py.\n",
        f"\\newcommand{{\\primaryStressTimes}}{{{min(times):.2f}--{max(times):.2f}}}\n",
        tabular_macro("primaryBudgetRows", primary_rows),
        tabular_macro("raisedBudgetRows", raised_rows),
        tabular_macro("raisedStressRows", stress_rows),
        tabular_macro("raisedEndRows", end_rows),
        tabular_macro("tightBudgetRows", tight_rows),
        "\\newcommand{\\parentRatios}{" + " and ".join(f"{r:.1f}" for r in ratios) + "}\n",
        "\\newcommand{\\parentColdRatios}{" + " and ".join(f"{r:.1f}" for r in cold_ratios) + "}\n",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=HERE.parent)
    parser.add_argument("--table", type=Path, default=HERE / "src/budget-tables.tex")
    parser.add_argument("--write", action="store_true", help="regenerate the TeX table data")
    args = parser.parse_args()
    project = args.data_root
    if (project / "replication/completion/evidence").is_dir():
        project = project / "replication"
    generated = render(project)
    if args.write:
        args.table.write_text(generated, encoding="utf-8", newline="\n")
    elif args.table.read_text(encoding="utf-8") != generated:
        raise ValueError("Published budget tables differ from archived receipts")
    print("Verified primary and raised-budget sweeps on 30 weights, both fallback intervals and the two selected tight pairs.")


if __name__ == "__main__":
    main()
