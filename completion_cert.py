"""Certify a frozen field using the original command or Python interface.

Implementation: https://github.com/tianmuliangfeng/neural-energy-error-bounds/blob/main/replication/completion/code/completion_cert.py
"""
import argparse
from functools import wraps
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tools.prepare_replication import ensure_workspace


_ROOT = Path(__file__).resolve().parent
_ARCHIVE = ensure_workspace()
# Load the frozen implementation separately from this same-named public entry point.
sys.path.insert(0, str(_ARCHIVE))
_spec = spec_from_file_location("_frozen_completion_cert", _ARCHIVE / "completion_cert.py")
_certificate = module_from_spec(_spec)
sys.modules[_spec.name] = _certificate
_spec.loader.exec_module(_certificate)

adaptive = _certificate.adaptive
legacy = _certificate.legacy
norm_interval = _certificate.norm_interval
record = _certificate.record


def _weight_path(path):
    """Prefer the caller's file; also accept paths from the original release."""
    path = Path(path)
    if path.exists():
        return path
    relative = path
    if path.is_absolute():
        if not path.is_relative_to(_ROOT):
            return path
        relative = path.relative_to(_ROOT)
    if relative.is_relative_to("replication"):
        relative = relative.relative_to("replication")
    classified = _ROOT / "replication" / relative
    if classified.is_file():
        return classified
    archived = _ARCHIVE / relative
    return archived if archived.is_file() else path


@wraps(_certificate.decode)
def decode(path):
    return _certificate.decode(_weight_path(path))


@wraps(_certificate.certify_file)
def certify_file(path, **options):
    return _certificate.certify_file(_weight_path(path), **options)


@wraps(_certificate.fair_enclosures)
def fair_enclosures(path, **options):
    return _certificate.fair_enclosures(_weight_path(path), **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=_certificate.__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--engine", choices=("adaptive", "legacy"), default="adaptive")
    args = parser.parse_args()
    print(json.dumps(certify_file(args.path, engine=args.engine), default=str, indent=2))
