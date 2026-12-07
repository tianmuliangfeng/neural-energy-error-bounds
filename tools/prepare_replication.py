"""Rebuild the paper's frozen directory layout from the browsable study folders."""
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory


# SHA-256 of SHA256SUMS in the release cited by the paper (ff0883f).
MANIFEST_DIGEST = "97b36bde3a285fb8f879ad4af6f7ba8746d23a2102ad0b4ee5af167f08ff4afa"
REPO_ROOT = Path(__file__).resolve().parents[1]


def read_layout(provenance, manifest):
    digests = {}
    for line in manifest.decode("utf-8").splitlines():
        digest, original = line.split("  ", 1)
        digests[original] = digest

    lines = (provenance / "replication-paths.tsv").read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "original\tlocation":
        raise ValueError("Expected original and location columns in replication-paths.tsv")
    moved = {}
    for row in lines[1:]:
        original, location = row.split("\t")
        if original not in digests or original in moved:
            raise ValueError(f"Unknown or repeated original file in replication-paths.tsv: {original}")
        if ("\\" in location or PureWindowsPath(location).drive
                or any(part in ("", ".", "..") for part in location.split("/"))):
            raise ValueError(f"Expected a relative archive path: {location}")
        moved[original] = location
    entries = [(original, moved.get(original, original), digest) for original, digest in digests.items()]
    if len({location.casefold() for _, location, _ in entries}) != len(entries):
        raise ValueError("Two frozen files map to the same location in replication/")
    return entries


def check_file(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen file differs from the paper's release: {path}")
    return data


def verify_workspace(workspace, entries):
    check_file(workspace / "SHA256SUMS", MANIFEST_DIGEST)
    for original, _, digest in entries:
        check_file(workspace / original, digest)


def ensure_workspace(repo_root=None) -> Path:
    """Verify the categorized sources and return a persistent, verified working copy."""
    root = REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    provenance = root / "provenance"
    manifest = check_file(provenance / "release-SHA256SUMS", MANIFEST_DIGEST)
    entries = read_layout(provenance, manifest)
    source = root / "replication"
    parent = root / ".replication-work"
    workspace = parent / MANIFEST_DIGEST[:12]
    if workspace.is_dir():
        for _, location, digest in entries:
            check_file(source / location, digest)
    else:
        parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".prepare-") as tmp:
            staged = Path(tmp) / "tree"
            staged.mkdir()
            for original, location, digest in entries:
                data = check_file(source / location, digest)
                target = staged / original
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            (staged / "SHA256SUMS").write_bytes(manifest)
            try:
                staged.rename(workspace)
            except OSError:
                # Another caller may have published a complete tree in the meantime.
                if not workspace.is_dir():
                    raise
    verify_workspace(workspace, entries)
    return workspace


if __name__ == "__main__":
    print(ensure_workspace())
