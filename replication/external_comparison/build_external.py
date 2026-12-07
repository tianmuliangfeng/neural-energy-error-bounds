"""Build the original release kernel and the functional adapter, and replay the official checkpoints."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
CHECKOUT = ROOT / "upstream"
SUBDIR = "Code/Function-Space-Bounds-for-NN/experiments/pde_revision_20261112"
SOURCE = CHECKOUT / SUBDIR
COMMIT = "4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a"
GIT_URL = "https://github.com/RubenDeAngelo/Function-Space-Bounds-for-NN.git"
ORIGINAL_SHA = "ada826d88a8b8cba06c6f8414541877c2cf7c5509511f10c376557a9b94ef19e"
SNAPSHOT_SHA = "6e42c3722179f4e27556baa6a328108739e9aa4387f6bdcca93178c840ef1184"
SUFFIX = ".exe" if os.name == "nt" else ""


def fetch_upstream():
    if not CHECKOUT.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", GIT_URL, CHECKOUT], check=True)
        subprocess.run(["git", "-C", CHECKOUT, "sparse-checkout", "set", "--no-cone",
                        "/" + SUBDIR + "/residual_kernel.cpp", "/*LICENSE*"], check=True)
        subprocess.run(["git", "-C", CHECKOUT, "checkout", "--detach", COMMIT], check=True)
    verified_head()
    if not (CHECKOUT / ".git").exists():
        return
    files = ["residual_kernel.cpp", "poisson_model/network.txt", "cdr_model/network.txt",
             "validation/full-replay/*.csv", "validation/replay-1024.json"]
    subprocess.run(["git", "-C", CHECKOUT, "sparse-checkout", "add", "--skip-checks",
                    *["/" + SUBDIR + "/" + f for f in files]], check=True)


def verified_head():
    if not (CHECKOUT / ".git").exists():
        for relative in snapshot():
            assert_release_file(CHECKOUT / relative)
        return
    head = subprocess.check_output(["git", "-C", CHECKOUT, "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise RuntimeError(f"Unexpected upstream commit: {head}")


def sha(path, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def snapshot():
    manifest = ROOT / "upstream_snapshot.json"
    if sha(manifest, normalize=True) != SNAPSHOT_SHA:
        raise RuntimeError("Modified upstream snapshot manifest")
    data = json.loads(manifest.read_bytes())
    if data["commit"] != COMMIT:
        raise RuntimeError("Unexpected snapshot commit")
    return data["git_blobs"]


def assert_release_file(path):
    relative = path.relative_to(CHECKOUT).as_posix()
    if (CHECKOUT / ".git").exists():
        expected = subprocess.check_output(["git", "-C", CHECKOUT, "rev-parse", COMMIT + ":" + relative],
                                           text=True).strip()
    else:
        expected = snapshot()[relative]
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(f"blob {len(content)}\0".encode("ascii") + content).hexdigest() != expected:
        raise RuntimeError(f"Release input modified: {relative}")


def build(original_only):
    verified_head()
    source = SOURCE / "residual_kernel.cpp"
    if sha(source, normalize=True) != ORIGINAL_SHA:
        raise RuntimeError("Modified upstream kernel")
    BUILD.mkdir(exist_ok=True)
    native = BUILD / "msys2" / "ucrt64" / "bin" / "g++.exe"
    compiler = os.environ.get("CXX") or (str(native) if native.exists() else shutil.which("g++"))
    if not compiler:
        raise RuntimeError("Install g++/GMP/MPFR, or on Windows run python3.14 bootstrap_msys2.py")
    env = dict(os.environ)
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
    # GCC/binutils use narrow paths for intermediate objects on Windows.
    for key in ("TMPDIR", "TMP", "TEMP"):
        env[key] = str(BUILD)
    flags = ["-O3", "-std=c++17", "-I", str(BUILD)]
    if os.name == "nt":
        flags += ["-Wl,--no-insert-timestamp", "-static"]
    targets = [(source, "residual_kernel")]
    if not original_only:
        subprocess.run([sys.executable, ROOT / "external_adapter.py", "--prepare"], check=True)
        targets.append((ROOT / "external_adapter.cpp", "external_adapter"))
    for code, name in targets:
        exe = BUILD / (name + SUFFIX)
        subprocess.run([compiler, *flags, str(code), "-o", str(exe),
                        "-lmpfr", "-lgmpxx", "-lgmp"], env=env, check=True)
        print(exe, flush=True)
    return subprocess.check_output([compiler, "--version"], env=env, text=True).splitlines()[0]


def replay(compiler, destination):
    exe = BUILD / ("residual_kernel" + SUFFIX)
    report = {"commit": COMMIT, "source_sha256_lf": ORIGINAL_SHA,
              "compiler": compiler, "platform": platform.platform(), "executable_sha256": sha(exe),
              "cases": []}
    spec = SOURCE / "validation" / "replay-1024.json"
    assert_release_file(spec)
    records = json.loads(spec.read_text())
    with tempfile.TemporaryDirectory(dir=BUILD) as scratch:
        for frozen in records:
            case, policy = frozen["case"], frozen["policy"]
            history = Path(scratch) / f"{case}-{policy}.csv"
            gold = SOURCE / "validation" / "full-replay" / history.name
            model = SOURCE / (case + "_model") / "network.txt"
            assert_release_file(gold)
            assert_release_file(model)
            t0 = time.perf_counter()
            subprocess.run([exe, model, case, policy, str(frozen["leaf_cap"]), history, "0"], check=True)
            dt = time.perf_counter() - t0
            with history.open() as actual, gold.open() as reference:
                got = list(csv.DictReader(actual))
                expected = [row for row in csv.DictReader(reference) if int(row["leaves"]) <= frozen["leaf_cap"]]
            keys = ("leaves", "evaluations", "lower", "upper", "gap")
            if len(got) != frozen["matching_records"] or len(got) != len(expected):
                raise RuntimeError(f"Checkpoint count mismatch for {case}-{policy}")
            for a, b in zip(got, expected):
                if any(a[k] != b[k] for k in keys):
                    raise RuntimeError(f"{case}-{policy} differs at leaf {a['leaves']}")
            report["cases"].append({**frozen, "model_sha256_lf": sha(model, True),
                                    "reference_history_sha256_lf": sha(gold, True),
                                    "checked_fields": list(keys), "terminal": {k: got[-1][k] for k in keys},
                                    "process_seconds": dt})
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-upstream", action="store_true")
    parser.add_argument("--bootstrap-windows", action="store_true",
                        help="On Windows, extract the locked MSYS2 packages (requires 64-bit Python 3.14+).")
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validation-output", type=Path,
                        default=ROOT / "validation" / "upstream_replay.json",
                        help="Output JSON path for the official replay.")
    args = parser.parse_args()
    if args.bootstrap_windows and os.name == "nt":
        if sys.version_info < (3, 14):
            parser.error("--bootstrap-windows needs Python 3.14+ for .tar.zst support.")
        from bootstrap_msys2 import bootstrap
        bootstrap()
    if args.fetch_upstream:
        fetch_upstream()
    compiler_version = build(args.original_only)
    if args.validate:
        replay(compiler_version, args.validation_output)
