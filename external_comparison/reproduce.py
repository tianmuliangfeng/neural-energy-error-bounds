"""Run the integrator comparison with the command printed in Appendix C.4.

Implementation: https://github.com/tianmuliangfeng/neural-energy-error-bounds/blob/main/replication/external_comparison/code/reproduce.py
"""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_replication import ensure_workspace


if __name__ == "__main__":
    workspace = ensure_workspace()
    source = workspace / "external_comparison"
    published = ROOT / "replication/external_comparison"
    # The frozen driver forwards --out to several workers which create subdirectories.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path)
    options, _ = parser.parse_known_args()
    if options.out is None:
        sys.argv.extend(["--out", str(published / "rerun")])
    else:
        output = options.out.resolve()
        if output in (published, source, published / "observations", source / "observations"):
            parser.error("Choose an --out directory separate from the archived integrator inputs.")
    sys.path.insert(0, str(source))
    runpy.run_path(str(source / "reproduce.py"), run_name="__main__")
