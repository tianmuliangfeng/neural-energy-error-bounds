"""Post hoc matched-width measurements on the two trained parents."""
import argparse
from pathlib import Path

from bench import LOCK, verify
from design import HERE, METHODS, PARENTS, TARGETS, cases, digest
from extra_budget import PROTOCOL as PRIOR_PROTOCOL, audit, load, run


PROTOCOL = HERE / "tight_pairs_protocol.json"
PROTOCOL_SHA256 = "6720d4a71305351236ac0f35287171e92b5e577b1cd38ace2d9a0915e6f5e816"


def spec():
    verify()
    p = load(PROTOCOL)
    assert digest(PROTOCOL) == PROTOCOL_SHA256
    assert p["implementation_lock_sha256"] == digest(LOCK)
    assert p["primary_protocol_sha256"] == digest(HERE / "protocol.json")
    assert p["supplemental_protocol_sha256"] == digest(PRIOR_PROTOCOL)
    assert p["cases"] == {key: digest(cases()[key]) for key in PARENTS}
    assert p["targets"] == TARGETS[:3] and p["seconds_per_sweep"] == 60 and p["leaf_guard"] == 524288
    assert p["schedule"] == [[key, method] for i,key in enumerate(PARENTS)
                              for method in (METHODS if i % 2 == 0 else METHODS[::-1])]
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run", "audit"])
    parser.add_argument("--out", type=Path, default=HERE / "tight_pairs")
    parser.add_argument("--primary", type=Path, default=HERE / "observations")
    parser.add_argument("--supplemental", type=Path, default=HERE / "extra_budget")
    args = parser.parse_args()
    protocol = spec()
    if args.action == "verify":
        print(PROTOCOL_SHA256)
    else:
        fn = run if args.action == "run" else audit
        fn(args.out, args.primary, protocol=protocol, protocol_hash=PROTOCOL_SHA256,
           supplemental=args.supplemental)
