"""Run the integrator comparison with the command printed in Appendix C.4.

Implementation: https://github.com/tianmuliangfeng/neural-energy-error-bounds/blob/main/replication/external_comparison/reproduce.py
"""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "replication" / "external_comparison"
    sys.path.insert(0, str(source))
    runpy.run_path(str(source / "reproduce.py"), run_name="__main__")
