"""Load the two original, hash-pinned arXiv ancillary ZIPs outside the measured trials."""
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
TITLE = "Two-Sided-Bounds-on-the-Energy-Norm-Error-of-Frozen-Neural-Networks-for-Layered-Diffusion"
ARCHIVES = {
    "integration-replication.zip": "efc3b291ae35f929db1e4a5d578e0d78b5a14b3f4a4f6c3f305b6a8e8d591b47",
    "pde-supplement.zip": "baefb6b5f3f352339fd45b007a70d1f0c12e7f5ec798cd9dacfae84b117dd191",
}
_temporary = None


@lru_cache(maxsize=1)
def activate():
    global _temporary
    locations = [HERE, HERE.parent, HERE / "anc", HERE.parent / "anc",
                 HERE.parents[1] / TITLE / "jcam" / "src" / "anc"]
    if os.environ.get("V2_ANC"):
        locations.insert(0, Path(os.environ["V2_ANC"]))
    source = next((p for p in locations if all((p / n).is_file() for n in ARCHIVES)), None)
    if source is None:
        raise FileNotFoundError("Set V2_ANC to the directory with both v1 ancillary ZIPs.")
    temp_root = os.path.abspath(tempfile.gettempdir())
    if os.name == "nt" and not temp_root.startswith("\\\\?\\"):
        temp_root = ("\\\\?\\UNC\\" + temp_root[2:] if temp_root.startswith("\\\\")
                     else "\\\\?\\" + temp_root)
    _temporary = tempfile.TemporaryDirectory(prefix="jv2-", dir=temp_root)
    for name, digest in ARCHIVES.items():
        path = source / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"The archived baseline differs: {name}")
        with ZipFile(path) as package:
            package.extractall(_temporary.name)
    flat = Path(_temporary.name) / "open-question-03-flux-certificate"
    sys.path[:0] = [str(flat), str(flat / "external_comparison")]
    return flat
