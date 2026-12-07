"""Rebuild the locked study and verify all archived matched fields and witnesses."""
from pathlib import Path
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    supplement = here / "completion" / "supplement"
    checks = (
        (here / "completion_study.py", "--retrain"),
        (supplement / "match_all.py", "--verify"),
        (supplement / "legacy_witnesses.py", "--verify"),
    )
    for script, mode in checks:
        subprocess.run([sys.executable, "-B", "-u", str(script), mode], cwd=here, check=True)
    print("Verified the locked study, all matched network bounds and both engines' witnesses.")


if __name__ == "__main__":
    main()
