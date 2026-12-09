"""Independent lower bounds on the Ritz functional from two temperature traces.

Run python anc/spike-bound/check_traces.py from the manuscript directory.
This implementation uses only Python integer and rational arithmetic. It reads
the archived weights and the opposing strict upper endpoints. It does not use
the validated quadrature implementation or its enclosures of the five fields
whose lower bounds are computed here.
"""
import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


SCALE = 2**48
ROOT = "arxiv_v2/full_run/"
SOURCE = Path(__file__).resolve().parents[1] / "abc-replication.zip"


def outward(lo, hi):
    return F((lo * SCALE).__floor__(), SCALE), F((hi * SCALE).__ceil__(), SCALE)


def tanh_point(x):
    """Enclose tanh(x) by an alternating series for exp on a reduced argument."""
    if x < 0:
        lo, hi = tanh_point(-x)
        return -hi, -lo
    if x >= 24:
        # exp(-2x) <= 2^-48 since e > 2; 1-tanh(x) <= 2 exp(-2x).
        return 1 - F(2, SCALE), F(1)
    u, halvings = 2*x, 0
    while u > F(1, 2):
        u /= 2
        halvings += 1
    # For 0 <= u <= 1/2 the partial sums of odd and even degree
    # bound exp(-u) below and above. Reverse each halving by squaring.
    term, total = F(1), F(1)
    for k in range(1, 12):
        term *= -u/k
        total += term
    lo, hi = outward(total, total + term*(-u)/12)
    for _ in range(halvings):
        lo, hi = outward(lo**2, hi**2)
    return outward((1-hi)/(1+hi), (1-lo)/(1+lo))


def linear(weights, bias, values):
    lo = hi = bias
    for w, (l, u) in zip(weights, values, strict=True):
        if w < 0:
            l, u = u, l
        lo += w*l
        hi += w*u
    return lo, hi


def layer(weights, biases, values):
    result = []
    for row, bias in zip(weights, biases, strict=True):
        lo, hi = linear(row, bias, values)
        result.append((tanh_point(lo)[0], tanh_point(hi)[1]))
    return result


class Traces:
    def __init__(self, raw):
        def rational(value):
            return [rational(v) for v in value] if isinstance(value, list) else F(value)
        net = raw["network"]
        assert raw["coordinate"] == "physical" and net["architecture"] == "dense_tanh2"
        assert raw["load"] in ("constant", "reciprocal")
        self.alpha, self.kappa = F(raw["interface"]), F(raw["kappa"])
        self.W1, self.b1, self.W2, self.b2, self.w, self.b = (
            rational(net[k]) for k in ("W1", "b1", "W2", "b2", "w3", "b3"))

    def value(self, x, a, b):
        h = layer(self.W1, self.b1, [(x, x), (a, b)])
        h = layer(self.W2, self.b2, h)
        lo, hi = linear(self.w, self.b, h)
        ends = [a*(1-a), b*(1-b)]
        large = F(1, 4) if a <= F(1, 2) <= b else max(ends)
        products = [v*y for v in (lo, hi) for y in (min(ends), large)]
        return outward(x*(1-x)*min(products), x*(1-x)*max(products))

    def bound(self, xa, xb, ya, yb, n):
        assert 0 < self.alpha <= xa < xb <= 1 and 0 <= ya < yb <= 1 and n > 0
        energy = F(0)
        dy = (yb-ya)/n
        for i in range(n):
            a, b = ya+i*dy, ya+(i+1)*dy
            l0, u0 = self.value(xa, a, b)
            l1, u1 = self.value(xb, a, b)
            jump = max(0, l1-u0, l0-u1)
            energy += self.kappa * dy * jump**2 / (xb-xa)
        # |f|<=1, |readout|<=|b|+sum|w_i|, integral of the boundary factor is 1/36.
        load = (abs(self.b) + sum(map(abs, self.w)))/18
        return energy, load


def check(write_table):
    with ZipFile(SOURCE) as archive:
        def read(path):
            return json.loads(archive.read(ROOT + path))
        manifest = read("AB/candidates.json")["candidates"]
        pairs = [pair for group in read("ranking/results.json")["groups"]
                 if F(group["target"]) == F(1, 10000)
                 for pair in group["comparisons"] if pair["numerical_check"] == "disagrees"]
        assert len(pairs) == 35
        records = []
        bounds = {}
        for pair in pairs:
            a, b = pair["a"], pair["b"]
            if "P3_physical_seed5" in (a, b):
                small = "P3_physical_seed5"
                large = b if a == small else a
            else:
                large = "P4_physical_seed3"
                assert large in (a, b)
                small = b if a == large else a
            assert pair["winner"] == small
            if large not in bounds:
                item = manifest[large]
                weights = archive.read(ROOT + "AB/" + item["path"])
                assert sha256(weights).hexdigest() == item["sha256"]
                field = Traces(json.loads(weights))
                if large.startswith("P3_"):
                    box = (F(".361"), F(".367"), F(".30"), F(".70"))
                    n = 80
                else:
                    box = (F(".4752082"), F(".4752101"), F(".48"), F(".52"))
                    n = 16
                energy, load = field.bound(*box, n)
                bounds[large] = energy-load
                floor = (100*bounds[large]).__floor__()
                print(f"{large}: F >= {floor//100}.{floor%100:02d}")
            record = read("ranking/strict/" + small + ".json")
            assert record["sha256"] == manifest[small]["sha256"]
            upper = min(F(row["upper"]) for row in record["checkpoints"])
            assert bounds[large] > upper, (large, small, float(bounds[large]), float(upper))
            records.append(dict(larger_field=large, larger_sha256=manifest[large]["sha256"],
                                trace_lower=str(bounds[large]), smaller_field=small,
                                smaller_sha256=record["sha256"], archived_upper=str(upper)))
        records.sort(key=lambda row: (row["larger_field"], row["smaller_field"]))
        path = Path(__file__).with_name("comparisons.csv")
        if write_table:
            with path.open("w", newline="", encoding="ascii") as out:
                writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        else:
            with path.open(newline="", encoding="ascii") as inp:
                assert list(csv.DictReader(inp)) == records
        print(f"{len(records)} strict inequalities checked from {len(bounds)} trace bounds.")
        for name in ("P3", "P4"):
            group = [r for r in records if r["larger_field"].startswith(name)]
            greatest = max(group, key=lambda r: F(r["archived_upper"]))
            print(f"{name}: greatest opposing upper endpoint "
                  f"{greatest['archived_upper']} ({greatest['smaller_field']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table", action="store_true", help="rebuild the exact comparison CSV")
    check(parser.parse_args().write_table)
