"""Certify a frozen field using the original command or Python interface.

Implementation: https://github.com/tianmuliangfeng/neural-energy-error-bounds/blob/main/replication/completion_cert.py
"""
import argparse
from functools import wraps
import json
from pathlib import Path
import sys


_ARCHIVE = Path(__file__).resolve().parent / "replication"
# The original modules import their siblings by name.
sys.path.insert(0, str(_ARCHIVE))
from replication import completion_cert as _certificate

adaptive = _certificate.adaptive
legacy = _certificate.legacy
norm_interval = _certificate.norm_interval
record = _certificate.record


def _weight_path(path):
    """Prefer the caller's file; also accept paths from the original release."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    archived = _ARCHIVE / path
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
