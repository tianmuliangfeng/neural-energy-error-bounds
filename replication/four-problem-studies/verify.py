"""Verify the distributed A/B/C records from a temporary copy using the standard library."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
BASELINES = {
    "integration-replication.zip": "efc3b291ae35f929db1e4a5d578e0d78b5a14b3f4a4f6c3f305b6a8e8d591b47",
    "pde-supplement.zip": "baefb6b5f3f352339fd45b007a70d1f0c12e7f5ec798cd9dacfae84b117dd191",
}


def verify_files():
    lines = (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = HERE / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    print(f"Verified {len(lines)} files from the manuscript archive.", flush=True)
    extra = HERE / "additional-checks"
    extra_lines = (extra / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in extra_lines:
        expected, name = line.split("  ", 1)
        path = extra / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for additional-checks/{name}")
    print(f"Verified {len(extra_lines)} files in additional-checks.", flush=True)


def main():
    verify_files()
    with TemporaryDirectory(prefix="energy-v2-") as directory:
        work = Path(directory)
        study = work / "arxiv_v2"
        shutil.copytree(HERE / "arxiv_v2", study)
        # The sealed Colab input includes both original arXiv ancillary files.
        with ZipFile(study / "cloud/colab/c-certification-input.zip") as package:
            for name, expected in BASELINES.items():
                data = package.read("anc/" + name)
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f"Original archive checksum mismatch for {name}")
                (work / name).write_bytes(data)

        run = "arxiv_v2/full_run/"
        pool = ["--pool", run + "AB"]
        methods = [
            ["experiments/assessment/full_assess.py", "verify", *pool, "--out", run + "assessment"],
            ["experiments/ranking/pool.py", "verify", *pool, "--out", run + "ranking"],
            ["experiments/assessment/compare_studies.py", "--assessment", run + "assessment",
             "--ranking", run + "ranking", "--out", run + "posthoc"],
            ["experiments/assessment/machine_check.py", "--assessment", run + "assessment",
             "--ranking", run + "ranking", *pool, "--output", run + "posthoc/machine_link.json"],
            ["experiments/ranking/replay.py"],
            ["cloud/import_c.py", "verify", "--run-root", run.rstrip("/")],
            ["revision_handoff/check_rendered_section.py"],
            ["check_decision_budget.py"],
            ["experiments/scaling/check_depth.py"],
            ["experiments/assessment/check_distance.py"],
        ]
        env = os.environ.copy()
        env.pop("PYTHONOPTIMIZE", None)
        env.pop("PYTHONPATH", None)
        env["V2_ANC"] = str(work)
        env["PYTHONUTF8"] = "1"
        for script, *args in methods:
            subprocess.run([sys.executable, "-B", str(study / script), *args],
                           cwd=work, env=env, check=True)
        # Reassemble an uncompressed abc-replication.zip in temp space for the ancillary audit scripts.
        extra = HERE / "additional-checks"
        audit_root = work / "anc"
        audit_root.mkdir()
        with ZipFile(audit_root / "abc-replication.zip", "w") as bundle:
            for item in sorted((HERE / "arxiv_v2").rglob("*")):
                if item.is_file():
                    bundle.write(item, item.relative_to(HERE).as_posix())
        for sub in ("route-audit", "scale-audit", "spike-bound"):
            shutil.copytree(extra / sub, audit_root / sub)
        for check_script in ("route-audit/check_routes.py",
                             "spike-bound/check_traces.py",
                             "scale-audit/scale_audit.py"):
            subprocess.run([sys.executable, "-B", str(audit_root / check_script)],
                           cwd=work, env=env, check=True)
    print("All A/B/C archived-record, regression, and additional audit checks passed.")


if __name__ == "__main__":
    main()
