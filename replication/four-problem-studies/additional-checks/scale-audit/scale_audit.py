"""Check the scale-study comparisons and optionally regenerate the manuscript figure.

From the manuscript directory:
    python anc/scale-audit/scale_audit.py
    python anc/scale-audit/scale_audit.py --figure figures/scaling-relations.pdf

The check uses the standard library. Drawing uses the original TikZ helpers in
the accompanying replication ZIP, XeLaTeX, and Times New Roman.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median
from zipfile import ZipFile


ARCHIVE = Path(__file__).resolve().parents[1] / "abc-replication.zip"
RUN = "arxiv_v2/full_run/"


def read_records():
    rows = {}
    with ZipFile(ARCHIVE) as archive:
        prefix = RUN + "scaling-analysis/per_weight/"
        for entry in sorted(archive.namelist()):
            if not entry.startswith(prefix) or not entry.endswith(".json"):
                continue
            job = Path(entry).stem
            diag = json.loads(archive.read(entry))
            width = json.loads(archive.read(RUN + f"scaling/{job}/widths.json"))
            abso = json.loads(archive.read(RUN + f"scaling/{job}/absolute.json"))
            field, trace = width["field"], width["trace"]
            assert field["sha256"] == diag["field"]["sha256"] == trace["weights_sha256"]
            assert field["sha256"] == abso["trace"]["weights_sha256"]
            assert job + ".json" == field["name"]
            assert trace["checkpoints"][-1]["target"] == "1/10000"
            rows[job] = field, trace, diag, abso["trace"]["certificate"]
    assert len(rows) == 228
    return rows


def audit(rows):
    positions, comparisons = Counter(), Counter()
    directional_ratios = defaultdict(list)
    by_arch, by_prob = defaultdict(Counter), defaultdict(Counter)
    tol_sq = Fraction(3, 200) ** 2
    tol_only_zero_lo = 0
    for job, (field, trace, diag, cert) in rows.items():
        clo, chi = Fraction(cert["lower_sq"]), Fraction(cert["upper_sq"])
        dims_key = (len(field["hidden_widths"]), field["hidden_widths"][0])
        prob_key = job.split("_", 1)[0]
        if chi <= tol_sq:
            by_arch[dims_key]["u_le_eps"] += 1
            by_prob[prob_key]["u_le_eps"] += 1
            if chi <= 4 * clo:
                assert cert["decision"] == "certified"
                by_arch[dims_key]["ratio"] += 1
                by_prob[prob_key]["ratio"] += 1
            else:
                assert cert["decision"] == "undecided"
                if clo == 0:
                    tol_only_zero_lo += 1
        elif clo > tol_sq:
            assert cert["decision"] == "above_tolerance"
            by_arch[dims_key]["above"] += 1
            by_prob[prob_key]["above"] += 1
        else:
            assert cert["decision"] == "undecided"
            by_arch[dims_key]["straddle"] += 1
            by_prob[prob_key]["straddle"] += 1
        end = trace["terminal"]
        lo, hi = Fraction(end["lower"]), Fraction(end["upper"])
        gauss = diag["float_gauss"]
        assert len(set(gauss["estimates"])) == 1
        value = Fraction.from_float(gauss["estimates"][0])
        position = "below" if value < lo else "above" if value > hi else "within"
        assert position == gauss["position_vs_certified_interval"]
        positions[position] += 1

        dims = tuple(field["hidden_widths"])
        if dims[0] == 32:
            for direction in diag["directions"]:
                sample = direction["sampled_max"]
                if sample:
                    bound = Fraction(direction["rigorous_derivative_div_factorial_upper"])
                    directional_ratios[len(dims)].append(float(bound / Fraction.from_float(sample)))

        if not job.endswith("_p0.0001"):
            continue
        base = rows[job.removesuffix("0.0001") + "0"][1]
        base_end = base["terminal"]
        direction = "overlap"
        if hi < Fraction(base_end["lower"]):
            direction = "decrease"
        elif lo > Fraction(base_end["upper"]):
            direction = "increase"
        cp, bp = trace["checkpoints"][-1], base["checkpoints"][-1]
        speed = "incomplete"
        if cp["hit"] and bp["hit"]:
            assert cp["seconds"] != bp["seconds"]
            speed = "faster" if cp["seconds"] < bp["seconds"] else "slower"
        comparisons[speed, direction] += 1
    assert sum(comparisons.values()) == 60
    print("Training-grid estimates by position:", dict(sorted(positions.items())))
    print("Cost at width 1e-4        Smaller error    Larger error    Overlap")
    for speed in ("faster", "slower", "incomplete"):
        counts = [comparisons[speed, direction] for direction in ("decrease", "increase", "overlap")]
        print(f"{speed:20s} {counts[0]:17} {counts[1]:15} {counts[2]:10}")
    print("Width 32, median bound / sampled coefficient:")
    for depth, samples in sorted(directional_ratios.items()):
        print(f"  depth {depth}: {median(samples):.5g} ({len(samples)} material-direction observations)")
    print("Absolute-error split by (depth, width): u_le_eps,ratio,above,straddle")
    tot = Counter()
    for key, c in sorted(by_arch.items()):
        tot += c
        print(f"  {key}: {c['u_le_eps']},{c['ratio']},{c['above']},{c['straddle']}")
    assert (tot["u_le_eps"], tot["ratio"], tot["above"], tot["straddle"]) == (115, 109, 68, 45)
    print(f"  All 228: {tot['u_le_eps']},{tot['ratio']},{tot['above']},{tot['straddle']} (tol_only_zero_lo={tol_only_zero_lo})")
    print("Absolute-error split by problem: u_le_eps,ratio,above,straddle")
    for key, c in sorted(by_prob.items()):
        assert c["u_le_eps"] + c["above"] + c["straddle"] == 57
        print(f"  {key}: {c['u_le_eps']},{c['ratio']},{c['above']},{c['straddle']}")


def draw(rows, destination):
    # Load the common chart geometry and typography from the original archived generator.
    sys.path.insert(0, str(ARCHIVE) + "/arxiv_v2")
    import study_figures as fig

    records = [(f, t, d) for f, t, d, _ in rows.values()]
    costs, work = fig.scale_points(records)
    depth = {field["parameters"]: len(field["hidden_widths"]) for field, _, _ in records}
    assert len(depth) == len(costs) == 9
    x0, y0, w, h = 45, 50, 144, 112
    x, xt, _ = fig.log_axis([p for p, _, _ in costs], x0, w)
    y, yt, _ = fig.log_axis([v for _, n, b in costs for v in (n, b)], y0, h)
    left = fig.chart(xt, x, yt, y, x0, y0, w, h, "Parameters", "Time per unit (ms)")
    left.append(fig.label(x0 + w / 2, 174, r"\textbf{Unit cost}"))

    def mark(xc, yc, layers, node):
        style = fig.BLUE + ",fill=" + fig.BLUE if node else fig.ORANGE + ",fill=white"
        if layers == 2:
            return fig.dot(xc, yc, style, 2.1)
        return (r"\filldraw[" + style + "] " + fig.xy(xc - 2, yc - 2)
                + " rectangle " + fig.xy(xc + 2, yc + 2) + ";")

    for p, n, b in costs:
        left.extend([mark(x(p), y(n), depth[p], True), mark(x(p), y(b), depth[p], False)])
    for ypos, layers, title in ((19, 2, "2 layers"), (7, 3, "3--4 layers")):
        left.extend([fig.label(98, ypos, title, "anchor=east"),
                     mark(107, ypos, layers, True), fig.label(112, ypos, "Node", "anchor=west"),
                     mark(140, ypos, layers, False), fig.label(145, ypos, "Box", "anchor=west")])

    # The right panel keeps the original axes, point opacity, and slope guide.
    x0 = 264
    sx, st, sl = fig.log_axis([norm for norm, _, _ in work], x0, w)
    ny, nt, nl = fig.log_axis([cells for _, cells, _ in work], y0, h)
    right = fig.chart(st, sx, nt, ny, x0, y0, w, h, "First-layer row norm", "Active panels")
    right.append(fig.label(x0 + w / 2, 174, r"\textbf{Work at target width}"))
    mx, my = sl[0] + .6 * (sl[1] - sl[0]), nl[0] + .73 * (nl[1] - nl[0])
    dx = min(.18 * (sl[1] - sl[0]), .09 * (nl[1] - nl[0]))
    right.append(fig.line(sx(10**(mx-dx)), ny(10**(my-2*dx)),
                          sx(10**(mx+dx)), ny(10**(my+2*dx)), "black!60,densely dashed"))
    for norm, cells, hit in sorted(work, key=lambda row: not row[2]):
        right.append(fig.dot(sx(norm), ny(cells), fig.BLUE + ",fill opacity=.62", 1.9)
                     if hit else fig.triangle(sx(norm), ny(cells), 2.6))
    right.append(fig.label(336, 13, r"{\color{studyBlue}$\bullet$ Reached}\quad "
                           r"{\color{studyOrange}$\triangle$ Censored}\quad -- -- Slope 2"))
    fig.draw(destination.parent, destination.stem, (left + right, 184))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="optional output path for the vector PDF")
    args = parser.parse_args()
    records = read_records()
    audit(records)
    if args.figure:
        if args.figure.suffix != ".pdf":
            parser.error("--figure must end with .pdf")
        draw(records, args.figure)
