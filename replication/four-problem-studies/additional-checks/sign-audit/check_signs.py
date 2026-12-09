"""Independent Gauss diagnostics for the 35 opposite signs in the pool study."""
import argparse
import csv
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
ROOT = "arxiv_v2/full_run/"
LEVELS = (4, 8, 16, 32, 64, 128)


def number(value):
    return float(Q(value))


class Field:
    def __init__(self, raw):
        self.alpha = number(raw["interface"])
        self.kappa = number(raw["kappa"])
        self.mapped = raw["coordinate"] == "resistance"
        self.reciprocal = raw["load"] == "reciprocal"
        net = raw["network"]
        if net["architecture"] != "dense_tanh2":
            raise ValueError("Expected two hidden layers")
        unpack = np.vectorize(number, otypes=[float])
        self.W1, self.b1, self.W2, self.b2, self.w, self.b = [
            unpack(net[k]) for k in ("W1", "b1", "W2", "b2", "w3", "b3")]

    def integrands(self, x, y, a, right):
        """Forward chain rule in physical coordinates; each row is one point."""
        R = self.alpha + (1 - self.alpha) / self.kappa
        if self.mapped:
            t = (self.alpha + (x - self.alpha) / a) / R if right else x / R
            slope = 1 / (R * a)
        else:
            t, slope = x, 1
        h = np.tanh(t * self.W1[:, 0] + y * self.W1[:, 1] + self.b1)
        k = np.tanh(h @ self.W2.T + self.b2)
        out = k @ self.w + self.b
        d1, d2 = 1 - h*h, (1 - k*k) * self.w
        nt = np.sum(((d1 * self.W1[:, 0]) @ self.W2.T) * d2, axis=1)
        ny = np.sum(((d1 * self.W1[:, 1]) @ self.W2.T) * d2, axis=1)
        t, y, x = t[:, 0], y[:, 0], x[:, 0]
        bt, by = t*(1-t), y*(1-y)
        gx = slope*by*((1-2*t)*out + bt*nt)
        gy = bt*((1-2*y)*out + by*ny)
        load = 2 * bt*by*out
        if self.reciprocal:
            load /= 1+x+y
        return a*(gx*gx + gy*gy), load


def axis(edges):
    nodes, weights = leggauss(8)
    half = np.diff(edges)[:, None] / 2
    points = edges[:-1, None] + (1 + nodes) * half
    return points.ravel(), (half * weights).ravel()


def integrate(field, xedges, yedges):
    y, wy = axis(yedges)
    energy = work = 0.
    peak, peak_x, peak_y = -1., 0., 0.
    for right, (edges, a) in enumerate(zip(xedges, (1., field.kappa))):
        x, wx = axis(edges)
        batch = max(1, 8192 // len(y))
        for i in range(0, len(x), batch):
            xs = x[i:i+batch]
            xp, yp = np.repeat(xs, len(y))[:, None], np.tile(y, len(xs))[:, None]
            g, load = field.integrands(xp, yp, a, right)
            energy += wx[i:i+batch] @ (g.reshape(-1, len(y)) @ wy)
            work += wx[i:i+batch] @ (load.reshape(-1, len(y)) @ wy)
            j = g.argmax()
            if g[j] > peak:
                peak, peak_x, peak_y = g[j], xp[j, 0], yp[j, 0]
    return dict(value=energy-work, gradient_energy=energy, twice_load=work,
                max_sampled_gradient_density=peak, peak_x=peak_x, peak_y=peak_y)


def read_inputs(z):
    def read(name):
        return json.loads(z.read(ROOT + name))
    groups = read("ranking/results.json")["groups"]
    pairs = [p for group in groups if Q(group["target"]) == Q(1, 10000)
             for p in group["comparisons"] if p["numerical_check"] == "disagrees"]
    manifest = read("AB/candidates.json")["candidates"]
    ids = sorted({p[k] for p in pairs for k in ("a", "b")})
    if (len(pairs), len(ids)) != (35, 37):
        raise ValueError("Unexpected disputed cohort")
    models = {}
    for name in ids:
        spec = manifest[name]
        raw = z.read(ROOT + "AB/" + spec["path"])
        strict = read("ranking/strict/" + name + ".json")
        original = read("ranking/diagnostic/" + name + ".json")
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == spec["sha256"] == strict["sha256"] == original["sha256"]
        values = json.loads(raw)
        assert name.startswith(spec["problem"] + "_" + spec["coordinate"] + "_")
        assert spec["coordinate"] == values["coordinate"]
        assert (Q(values["interface"]), Q(values["kappa"]), values["load"]) == {
            "P3": (Q(1,3), Q(40), "constant"),
            "P4": (Q(7,16), Q(1,40), "reciprocal")}[spec["problem"]]
        lo = max(Q(r["lower"]) for r in strict["checkpoints"])
        hi = min(Q(r["upper"]) for r in strict["checkpoints"])
        assert lo <= hi
        models[name] = (Field(values), lo, hi, original, digest)
    return models, pairs


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE.parent / "abc-replication.zip")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        models, pairs = read_inputs(z)
    results, rows = {}, []
    for name, (field, lo, hi, original, digest) in models.items():
        for n in LEVELS:
            xedges = [np.linspace(a, b, n+1) for a,b in ((0,field.alpha),(field.alpha,1))]
            data = integrate(field, xedges, np.linspace(0,1,n+1))
            value = data["value"]
            results[name, n] = value
            if n <= 8:
                expected = original["coarse" if n == 4 else "fine"]
                if not np.isclose(value, expected, rtol=1e-10, atol=5e-12):
                    raise ValueError(f"{name}: old and new Gauss disagree at {n}")
            rows.append(dict(name=name, sha256=digest, panels_per_axis=n, **data,
                             strict_low=str(lo), strict_high=str(hi),
                             inside=lo<=Q(float(value))<=hi))
        print(name, results[name,128], flush=True)
    write_csv(args.output / "integrals.csv", rows)
    comparisons = []
    for p in pairs:
        a, b = p["a"], p["b"]
        _, alo, ahi, _, _ = models[a]
        _, blo, bhi, _, _ = models[b]
        assert alo-bhi == Q(p["lower"]) and ahi-blo == Q(p["upper"])
        assert (ahi<blo and p["winner"]==a) or (bhi<alo and p["winner"]==b)
        comparisons.append(dict(a=a, b=b, strict_winner=p["winner"],
                                **{f"difference_{n}":results[a,n]-results[b,n] for n in LEVELS}))
    write_csv(args.output / "pairs.csv", comparisons)


if __name__ == "__main__":
    main()
