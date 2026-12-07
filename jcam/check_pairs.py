"""Rebuild the paired-error table from exact archived inputs (standard library)."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
TOL2 = Fraction(9, 40000)
WIDTH = Fraction(1, 10000)


def endpoint(value, upper):
    """Outward five-decimal square root with integer arithmetic."""
    scaled = value * 10**10
    root = isqrt(scaled.numerator // scaled.denominator)
    if upper and root * root < scaled:
        root += 1
    return f"{root // 100000}.{root % 100000:05d}"


def one_field(project, row):
    external = project / "external_comparison"
    case = row["case"] + "_" + row["coordinate"]
    weight = project / "completion/evidence/weights" / (case + ".json")
    receipt = json.loads((external / "observations" / ("r1_" + case + "_hermite.json")).read_bytes())
    assert receipt["round"] == 1 and receipt["case"] == case and receipt["method"] == "hermite"
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == receipt["weight_sha256"]
    model = json.loads(weight.read_bytes())
    assert model.get("coordinate", "physical") == row["coordinate"]
    assert all(model[k] == row[k] for k in ("load", "interface", "kappa"))
    record, = [r for r in receipt["rows"] if Fraction(r["target"]) == WIDTH]
    f_low, f_high = Fraction(record["lower"]), Fraction(record["upper"])
    assert record["status"] == "reached" and 0 <= f_high - f_low <= WIDTH
    e_low, e_high = Fraction(row["lower_sq"]), Fraction(row["upper_sq"])
    assert 0 <= e_low <= e_high
    accepted = e_high <= min(TOL2, 4 * e_low)
    assert accepted or e_low > TOL2
    assert row["decision"] == ("certified" if accepted else "above_tolerance")
    return e_low, e_high, f_low, f_high


def rows_from_archive(project):
    evidence = project / "completion/evidence/case_costs.csv"
    external = project / "external_comparison"
    protocols = external / "protocols"
    if not protocols.is_dir():
        protocols = external
    lock = json.loads((protocols / "implementation_lock.json").read_bytes())
    assert hashlib.sha256(evidence.read_bytes()).hexdigest() == lock["archive_reference_sha256"]
    with evidence.open(encoding="utf-8", newline="") as f:
        records = [r for r in csv.DictReader(f) if r["engine"] == "new"]
    fields = {(r["case"], r["coordinate"]): one_field(project, r) for r in records}
    assert len(records) == len(fields) == 24
    tex = []
    f_alone = 0
    for r in sorted((r for r in records if r["coordinate"] == "physical"), key=lambda r: r["case"]):
        xlo, xhi, fxlo, fxhi = fields[r["case"], "physical"]
        slo, shi, fslo, fshi = fields[r["case"], "resistance"]
        f_alone += fxlo > fshi
        lower = max(xlo - shi, fxlo - fshi)
        upper = min(xhi - slo, fxhi - fslo)
        assert 0 < lower <= upper
        scaled = lower * 10**8
        ticks = scaled.numerator // scaled.denominator
        reduction = f"{ticks // 100}.{ticks % 100:02d}"
        source = "1" if r["load"] == "constant" else "r"
        columns = [r["interface"], r["kappa"], source,
                   f"[{endpoint(xlo, False)},{endpoint(xhi, True)}]",
                   f"[{endpoint(slo, False)},{endpoint(shi, True)}]"]
        tex.append(" & ".join(["$" + v + "$" for v in columns] + [reduction]) + r" \\")
    assert f_alone == 11
    return tex


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=HERE.parent)
    p.add_argument("--table", type=Path, default=HERE / "src/experiments-appendix.tex")
    args = p.parse_args()
    project = args.data_root
    if (project / "replication/completion/evidence").is_dir():
        project = project / "replication"
    calculated = rows_from_archive(project)
    appendix = args.table.read_text(encoding="utf-8")
    displayed = appendix.split("% BEGIN PAIR ROWS\n", 1)[1].split("\n% END PAIR ROWS", 1)[0]
    if displayed.splitlines() != calculated:
        raise ValueError("Table differs from exact archive reconstruction:\n" + "\n".join(calculated))
    print("12 paired reductions positive; 11 positive from F alone; all printed rows match.")


if __name__ == "__main__":
    main()
