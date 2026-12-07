"""Build the distributable ZIP after the main and supplementary archives have been sealed.

From the project directory run python -B completion/supplement/package_reproduction.py.
After extracting the ZIP, run python -B open-question-03-flux-certificate/reproduce_completion.py.
"""

from hashlib import sha256
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PROJECT = Path(__file__).resolve().parents[2]
TOP = "open-question-03-flux-certificate"
SUPPLEMENT = "completion/supplement"
EVIDENCE = "completion/evidence"
MATCHES = SUPPLEMENT + "/all_matches"
WITNESSES = SUPPLEMENT + "/legacy_witnesses"
DESTINATION = PROJECT / "completion" / "reproduction.zip"
sys.path.insert(0, str(PROJECT))
from completion_study import sources


def stream_digest(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def local_file(name):
    posix = PurePosixPath(name)
    if (not posix.parts or name != posix.as_posix() or posix.is_absolute()
            or PureWindowsPath(name).drive or "\\" in name or ":" in name
            or any(p in {".", "..", "__pycache__", ".git", "in_progress", "tmp", "temp"}
                   for p in posix.parts)
            or posix.suffix.lower() in {".zip", ".pyc", ".pyo", ".tmp"}):
        raise ValueError(f"Invalid archive member {name!r}")
    path = PROJECT / posix
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular file within the project: {name}")
    return path


def collect():
    manifest = {}

    def add(name, expected=None):
        with local_file(name).open("rb") as stream:
            digest = stream_digest(stream)
        if expected is not None and digest != expected:
            raise ValueError(f"Stored SHA-256 differs for {name}")
        if manifest.setdefault(name, digest) != digest:
            raise ValueError(f"File changed while building the manifest: {name}")
        return digest

    def document(name):
        data = local_file(name).read_bytes()
        if add(name) != sha256(data).hexdigest():
            raise ValueError(f"Metadata changed while reading {name}")
        return json.loads(data)

    def checked_directory(directory, record_name, entries):
        base = PROJECT / directory
        actual = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
        if record_name in entries or actual != set(entries) | {record_name}:
            raise ValueError(f"Files in {directory} differ from {record_name}")
        for member, expected in entries.items():
            add(f"{directory}/{member}", expected)

    lock_name = "completion/lock.json"
    lock = document(lock_name)
    if sources() != lock["sources"]:
        raise ValueError("Source and development inventory differs from the preregistration")
    for entries in (lock["sources"], lock["history"]["files"]):
        for name, expected in entries.items():
            add(name, expected)

    receipt_name = EVIDENCE + "/receipt.json"
    receipt = document(receipt_name)
    if (receipt["lock_sha256"] != manifest[lock_name] or
            not lock["locked_utc"] < receipt["started_utc"] < receipt["completed_utc"]):
        raise ValueError("Main receipt has a different lock or invalid chronology")
    checked_directory(EVIDENCE, "receipt.json", receipt["files"])

    match_script = SUPPLEMENT + "/match_all.py"
    match_receipt = document(MATCHES + "/receipt.json")
    if (match_receipt["primary_lock_sha256"] != manifest[lock_name] or
            match_receipt["primary_receipt_sha256"] != manifest[receipt_name]):
        raise ValueError("Matched-field supplement refers to another primary archive")
    add(match_script, match_receipt["source_sha256"])
    checked_directory(MATCHES, "receipt.json", match_receipt["files"])

    index = document(WITNESSES + "/index.json")
    if (index["schema"] != "legacy_witness_supplement_v1" or
            index["archive_receipt_sha256"] != manifest[receipt_name] or
            index["distinct_witnesses"] != len(index["fields"])):
        raise ValueError("Legacy witness index differs from the primary archive or field inventory")
    checked_directory(WITNESSES, "index.json", index["fields"])

    for name in (
            "reproduce_completion.py", SUPPLEMENT + "/legacy_witnesses.py",
            SUPPLEMENT + "/package_reproduction.py", "completion_report.md",
            "completion_theory.md", "completion_integration.md", "completion_fem.md",
            "completion_reference_proof.md", "phase8_integral_proof.md",
            "phase6_integral_proof.md", "phase5_pde_proof.md", "phase5_integral_proof.md",
            "phase8.md", "phase7_contrast_proof.md"):
        add(name)
    return manifest


def build():
    manifest = collect()
    names = {f"{TOP}/{name}": digest for name, digest in manifest.items()}
    if len(names) != len({name.casefold() for name in names}):
        raise ValueError("Member paths would collide on a case-insensitive filesystem")
    with TemporaryDirectory(dir=DESTINATION.parent) as temp:
        bundle = Path(temp) / "reproduction.zip"
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
            for name in sorted(manifest):
                info = ZipInfo(f"{TOP}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = ZIP_DEFLATED
                with local_file(name).open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                    copyfileobj(source, target, length=1 << 20)
        with ZipFile(bundle) as archive:
            actual = archive.namelist()
            if len(actual) != len(names) or set(actual) != set(names):
                raise ValueError("ZIP member inventory differs from the verified source inventory")
            for name in actual:
                # Reading each member to EOF also checks its ZIP CRC.
                with archive.open(name) as stream:
                    if stream_digest(stream) != names[name]:
                        raise ValueError(f"Published ZIP payload differs for {name}")
        bundle.replace(DESTINATION)
    with DESTINATION.open("rb") as stream:
        print(f"{DESTINATION}  ({len(names)} files, SHA-256 {stream_digest(stream)})")


if __name__ == "__main__":
    build()
