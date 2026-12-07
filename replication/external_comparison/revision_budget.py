"""Complete the post-review high-leaf comparison on the 26 remaining inputs."""
import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from bench import LOCK
from design import HERE, METHODS, TARGETS, cases, digest
from extra_budget import PROTOCOL as ORIGINAL_PROTOCOL, audit, load, run, spec as original_spec


PROTOCOL = HERE / "revision_budget_protocol.json"
PROTOCOL_SHA256 = "da3a739e1d9ffb5111d16fa20df1b60aa320f5b42c25a1f2c2ac0feb4bc0d255"
ARCHIVE = HERE / "revision_budget"


def spec():
    original = original_spec()
    p = load(PROTOCOL)
    weights = {k: digest(path) for k, path in cases().items() if k not in original["cases"]}
    assert digest(PROTOCOL) == PROTOCOL_SHA256
    assert p["supplemental_protocol_sha256"] == digest(ORIGINAL_PROTOCOL)
    assert p["original_sensitivity_audit_sha256"] == digest(HERE / "extra_budget/audit.json")
    assert p["primary_protocol_sha256"] == digest(HERE / "protocol.json")
    assert p["implementation_lock_sha256"] == digest(LOCK)
    assert len(weights) == 26 and p["cases"] == weights
    assert p["leaf_guard"] == original["leaf_guard"] and p["seconds_per_sweep"] == original["seconds_per_sweep"]
    assert p["rounds"] == 1 and p["targets"] == TARGETS
    assert p["schedule"] == [[k, m] for i, k in enumerate(weights)
                             for m in (METHODS if i % 2 == 0 else METHODS[::-1])]
    return p


def verify_archive():
    p = spec()
    expected = {f"{k}_{m}.json" for k, m in p["schedule"]}
    receipts = ARCHIVE / "observations"
    assert {f.name for f in receipts.iterdir()} == expected
    original_host = load(LOCK)["original_machine"]
    for name in expected:
        assert load(receipts / name)["host"] == original_host
    with TemporaryDirectory() as temp:
        fresh = Path(temp)
        copytree(receipts, fresh / "observations")
        audit(fresh, HERE / "observations", protocol=p, protocol_hash=PROTOCOL_SHA256)
        for name in ("audit.json", "checkpoints.csv", "paired.csv"):
            if (fresh/name).read_text(encoding="utf-8") != (ARCHIVE/name).read_text(encoding="utf-8"):
                raise ValueError(f"Recomputed review-batch archive differs at {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run", "audit"])
    parser.add_argument("--out", type=Path, default=HERE / "rerun" / "revision_budget")
    parser.add_argument("--primary", type=Path, default=HERE / "observations")
    args = parser.parse_args()
    if args.action == "verify":
        verify_archive()
    else:
        fn = run if args.action == "run" else audit
        fn(args.out, args.primary, protocol=spec(), protocol_hash=PROTOCOL_SHA256)
