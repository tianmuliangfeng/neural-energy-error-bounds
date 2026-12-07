"""Bridge the pinned Gründler et al. MPFR box integrator to frozen rational models."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
UPSTREAM = (HERE / "upstream/Code/Function-Space-Bounds-for-NN/experiments"
            / "pde_revision_20261112/residual_kernel.cpp")
SOURCE_SHA256_LF = "ada826d88a8b8cba06c6f8414541877c2cf7c5509511f10c376557a9b94ef19e"
BUILD = HERE / "build"


def prepare():
    """Generate the rational-coefficient first-jet variant of the pinned source."""
    source = UPSTREAM.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256_LF:
        raise ValueError("The upstream kernel differs from the registered source.")
    changes = (
        ('if(c.low()!=q||c.high()!=q)throw std::runtime_error("inexact model coefficient");', 'c.check();'),
        ('if(a.b[i].low()!=b||a.b[i].high()!=b)throw std::runtime_error("inexact bias");',
         'a.b[i].check();'),
        ('// c is an exact scalar; directed fused multiply-add encloses each sum.',
         '// The exact rational has a known sign. Each product endpoint also selects the coefficient endpoint by the sign of the selected factor.'),
        ('mpfr_fma(out[i][p].l,c.l,pos?v[j][p].l:v[j][p].h,out[i][p].l,MPFR_RNDD);',
         'auto vl=pos?v[j][p].l:v[j][p].h;\n'
         '    mpfr_fma(out[i][p].l,mpfr_sgn(vl)>=0?c.l:c.h,vl,out[i][p].l,MPFR_RNDD);'),
        ('mpfr_fma(out[i][p].h,c.h,pos?v[j][p].h:v[j][p].l,out[i][p].h,MPFR_RNDU);',
         'auto vh=pos?v[j][p].h:v[j][p].l;\n'
         '    mpfr_fma(out[i][p].h,mpfr_sgn(vh)>=0?c.h:c.l,vh,out[i][p].h,MPFR_RNDU);'),
        ('for(int p=0;p<5;p++)', 'for(int p=0;p<3;p++)'),
        ('out[i][3]=t[2]*sq(out[i][1])+t[1]*out[i][3];out[i][4]=t[2]*sq(out[i][2])+t[1]*out[i][4];', ''),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Could not apply the rational-coefficient adaptation.")
        source = source.replace(old, new)
    BUILD.mkdir(exist_ok=True)
    output = BUILD / "external_upstream.inc"
    output.write_text(source, encoding="utf-8")
    return output


def rational(value):
    if type(value) not in (str, int, Fraction):
        raise ValueError("Expected an exact rational string or integer.")
    return Fraction(value)


def encode_model(model):
    if model.get("architecture") != "dense_tanh2":
        raise ValueError("Expected a dense_tanh2 model.")
    layers = [(model["W1"], model["b1"]), (model["W2"], model["b2"]),
              ([model["w3"]], [model["b3"]])]
    lines = ["3"]
    inputs = 2
    for weights, biases in layers:
        if not weights or len(weights) != len(biases) or any(len(w) != inputs for w in weights):
            raise ValueError("Invalid layer dimensions.")
        lines.append(f"{inputs} {len(weights)}")
        for row, bias in zip(weights, biases):
            lines.append(" ".join(str(rational(c)) for c in [*row, bias]))
        inputs = len(weights)
    return "\n".join(lines) + "\n"


def integrate(path, targets, max_cells, seconds):
    """Return one strict same-functional enclosure per requested width."""
    start = time.perf_counter()
    targets = [rational(q) for q in targets]
    if not targets or any(q <= 0 for q in targets) or any(a <= b for a,b in zip(targets,targets[1:])):
        raise ValueError("Targets must be positive and strictly descending.")
    if max_cells < 2 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive time budget and at least two cells.")
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    coordinate = model.get("coordinate", "physical")
    load = model["load"]
    interface, kappa = rational(model["interface"]), rational(model["kappa"])
    if not (0 < interface < 1 and kappa > 0 and coordinate in ("physical", "resistance")
            and load in ("constant", "reciprocal")):
        raise ValueError("Unsupported PDE or coordinate convention.")
    exe = BUILD / ("external_adapter.exe" if os.name == "nt" else "external_adapter")
    with tempfile.TemporaryDirectory() as folder:
        netpath = Path(folder) / "network.txt"
        netpath.write_text(encode_model(model), encoding="ascii")
        args = [str(exe), netpath.name, str(interface), str(kappa), coordinate, load,
                str(max_cells), *map(str, targets)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="ascii", bufsize=1, cwd=folder) as proc:
            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError(f"Native adapter failed to start (exit {proc.wait()}).")
            remaining = max(0.0, seconds - (time.perf_counter() - start))
            proc.stdin.write(f"{remaining:.17g}\n")
            proc.stdin.flush()
            proc.stdin.close()
            rows = []
            for line in proc.stdout:
                elapsed = time.perf_counter() - start
                row = json.loads(line)
                row["elapsed_seconds"] = elapsed
                rows.append(row)
            if proc.wait() or [row["target"] for row in rows] != list(map(str, targets)):
                raise RuntimeError("Native adapter did not return all targets.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--targets", nargs="+", default=["1/8", "1/64", "1/1000", "1/10000"])
    parser.add_argument("--max-cells", type=int, default=2048)
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    if args.prepare:
        print(prepare())
    else:
        if not args.model:
            parser.error("Supply a frozen model path or --prepare.")
        print(json.dumps(integrate(args.model, args.targets, args.max_cells, args.seconds), indent=2))
