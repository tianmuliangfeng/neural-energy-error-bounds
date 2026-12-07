"""Package the external comparison and verify the archive's member digests."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PREFIX = "open-question-03-flux-certificate"
ARCHIVE = HERE / "flux-certificate-external-comparison-revised.zip"
CHECKSUMS = "SHA256SUMS"
RESULT_DIRS = ("stress_weights", "observations", "results", "validation",
               "extra_budget", "tight_pairs", "revision_budget")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe_relative(name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ":" in name or "\\" in name or any(
            part in ("..", ".git", "__pycache__") for part in rel.parts):
        raise ValueError(f"Unexpected archive path {name!r}")
    return rel


def upstream_blob(checkout, relative, oid):
    path = checkout / safe_relative(relative)
    if path.is_file():
        data = path.read_bytes().replace(b"\r\n", b"\n")
    else:
        data = subprocess.check_output(["git", "-C", str(checkout), "cat-file", "blob", oid])
    computed = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if computed != oid:
        raise ValueError(f"Upstream release blob mismatch at {relative}")
    return data


def content():
    # Include the parent study library so this also covers imports used only by
    # the manufactured checks. Its runtime imports are local or standard library.
    paths = set(PROJECT.glob("*.py"))
    paths.update(PROJECT.glob("completion*.md"))
    paths.update(PROJECT / name for name in (
        "phase8_integral_proof.md", "completion/protocol.json", "completion/lock.json",
        "completion/stress/results.json",
    ))
    paths.update((PROJECT / "completion/evidence").glob("*.csv"))
    paths.update((PROJECT / "completion/evidence/weights").glob("*.json"))
    for suffix in ("*.py", "*.cpp", "*.md", "*.json"):
        paths.update(HERE.glob(suffix))
    for directory in RESULT_DIRS:
        for path in (HERE / directory).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".csv", ".md"):
                paths.add(path)
    files = {p.relative_to(PROJECT).as_posix(): p.read_bytes() for p in paths}
    snap = json.loads(files["external_comparison/upstream_snapshot.json"])
    for name, oid in snap["git_blobs"].items():
        files[f"external_comparison/upstream/{name}"] = upstream_blob(HERE/"upstream", name, oid)
    protocol = json.loads(files["external_comparison/protocol.json"])
    for model in protocol["frozen_inputs"].values():
        if sha(files[model["path"]]) != model["sha256"]:
            raise ValueError(f"Registered weight mismatch for {model['path']}")
    lock = json.loads(files["external_comparison/implementation_lock.json"])
    for key, expected in lock["source_sha256_lf"].items():
        if sha(files[key].decode("utf-8-sig").replace("\r\n", "\n").encode()) != expected:
            raise ValueError(f"Implementation lock mismatch for {key}")
    if sha(files["completion/evidence/case_costs.csv"]) != lock["archive_reference_sha256"]:
        raise ValueError("Original certificate table digest mismatch")
    replay = json.loads(files["external_comparison/results/fixed_replay.json"])
    if (replay["cases_passed"], replay["endpoint_pairs_passed"]) != (30, 240):
        raise ValueError("Incomplete primary endpoint replay manifest")
    revision = "external_comparison/revision_budget/"
    extension = json.loads(files[revision + "audit.json"])
    if (extension["sweeps"], extension["rows"]) != (52, 208):
        raise ValueError("Incomplete high-leaf extension")
    expected = {revision + "observations/" + name: checksum
                for name, checksum in extension["output_sha256"].items()}
    actual = {name: sha(data) for name, data in files.items()
              if name.startswith(revision + "observations/")}
    if len(expected) != 52 or actual != expected:
        raise ValueError("High-leaf extension receipts differ from their audit")
    files["REPLICATION.txt"] = (
        "External comparison of certified integrals for frozen layered diffusion networks.\n\n"
        "Open external_comparison/README.md for results, external_comparison/paper_main.md\n"
        "for the original comparison and external_comparison/BUILD.md for build requirements.\n"
        "The revised high-leaf comparison retains four cases in extra_budget and adds\n"
        "26 in revision_budget. Both directories are under external_comparison.\n"
        "From this directory, audit the archived evidence without a compiler or network:\n"
        "  python -B external_comparison/reproduce.py --archived\n"
        "To rebuild both kernels and replay the 240 exact primary endpoint pairs:\n"
        "  python -B external_comparison/reproduce.py --all-fixed\n"
        "To remeasure on your machine, omit --all-fixed. The compiler or its numerical\n"
        "libraries may need downloading. The 10 pinned upstream files and license are included.\n"
        "This package reproduces the external integrator experiment. The original PDE-study\n"
        "tables and library provide its historical inputs and context.\n\n"
        "SHA256SUMS lists every other file relative to this directory.\n"
    ).encode()
    return files


def verify_archive(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        index = f"{PREFIX}/{CHECKSUMS}"
        expected = {}
        for line in archive.read(index).decode().splitlines():
            digest, name = line.split("  ", maxsplit=1)
            member = f"{PREFIX}/{safe_relative(name).as_posix()}"
            if member in expected:
                raise ValueError(f"Duplicate checksum entry for {member}")
            expected[member] = digest
        if set(names) != expected.keys() | {index}:
            raise ValueError("The archive contents differ from its checksum index")
        for name, digest in expected.items():
            if sha(archive.read(name)) != digest:
                raise ValueError(f"Archive digest mismatch for {name}")
    return len(expected)


def create(path):
    files = content()
    files[CHECKSUMS] = "".join(f"{sha(files[name])}  {name}\n" for name in sorted(files)).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial",
                            delete=False) as fresh:
        scratch = Path(fresh.name)
    try:
        with ZipFile(scratch, "w") as archive:
            for name in sorted(files):
                info = ZipInfo(f"{PREFIX}/{safe_relative(name).as_posix()}", (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
        verify_archive(scratch)
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARCHIVE)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    if not options.verify_only:
        create(options.out)
    count = verify_archive(options.out)
    print(f"{options.out.name}: {count} checksummed files, {options.out.stat().st_size} bytes, "
          f"SHA256={sha(options.out.read_bytes())}")
