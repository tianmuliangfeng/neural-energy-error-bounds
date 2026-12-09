"""Build the arXiv-v2 development preview in temporary copies and replay its source bundle."""
import argparse
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
V1_NAME = "Two-Sided-Bounds-on-the-Energy-Norm-Error-of-Frozen-Neural-Networks-for-Layered-Diffusion"
V1_DIGESTS = {
    "preprint.pdf": "facbb9c84e3b7699ad2144d60587dbc65605d5b3c759ae3e9c5723ab5eab6d82",
    "arxiv-source.tar.gz": "af3a6ae858df746c90e7e154503e7cced057245265cc73cd3d4ccd174c0deb7c",
    "jcam-source.zip": "c40aababca4b4b46e80115913d18779bbd1127c69ff38419f794c4e8fedd248a",
    "jcam-replication.zip": "9c9fc6007ba6f96e27ac9dd5b571e4c8c8640731ddf048f565003b0652f810db",
}
OVERLAY = ("main.tex", "theory.tex", "experiments.tex", "pilot-experiments.tex",
           "experiments-appendix.tex", "certificates-figure.tex", "references.bib")
PREFIX = "arxiv-v2-development-preview"
MARK = r"{\small\noindent\textbf{Development preview for arXiv v2.} Supplementary experiments are in progress.\par}"
CORE = ("hardware.py", "baseline.py", "check_decision_budget.py")
PROBES = ("P1_resistance_d2_m4_seed0_p0", "P1_resistance_d2_m8_seed0_p0",
          "P1_resistance_d2_m16_seed0_p0", "P1_resistance_d2_m32_seed0_p0",
          "P1_resistance_d2_m64_seed0_p0", "P1_resistance_d3_m16_seed0_p0",
          "P1_resistance_d3_m32_seed0_p0", "P1_resistance_d4_m16_seed0_p0",
          "P1_resistance_d4_m32_seed0_p0")
OUTDATED_LOG = r"Rerun to get|Label\(s\) may have changed|rerunfilecheck Warning"
BAD_LOG = (r"undefined|multiply defined|Rerun to|get cross-references right|Overfull \\[hv]box|"
           r"duplicate destination|destination with the same identifier|duplicate ignored|"
           r"has been referenced but does not exist|Missing character")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def approved_evidence():
    """Only include the source and data of the completed local studies."""
    files = list(CORE)
    a = "experiments/assessment/"
    files.extend(a+n for n in ("trial.py","distance.py","check_distance.py",
                               "distance_checks.json","distance_proof.md"))
    for folder, routes in (("pilot",("adaptive","fixed_cold","fixed_shared")),
                           ("distance_pilot_checked",("distance","gauss"))):
        files.append(a+folder+"/protocol.json")
        files.extend(f"{a}{folder}/r1_P{i}_{r}.json" for i in range(1,5) for r in routes)
    b = "experiments/ranking/"
    files.extend(b+n for n in ("replay.py","protocol.json","results.json","gauss_diagnostics.json",
                               "README.md","pool.py","pool_protocol.json"))
    p = "experiments/pool/"
    files.extend(p+n for n in ("generate.py","check_pilot.py","protocol.json","README.md","pilot-check.json",
                               "pilot/pool.json","pilot/candidates.json","pilot/registration/lock.json"))
    records = json.loads((HERE/p/"pilot/candidates.json").read_bytes())["candidates"]
    if len(records) != 13 or any(not re.fullmatch(r"P1_resistance_(?:seed0|checkpoint\d+|noise0\.0(?:01|1)_rep[01])", k)
                                  for k in records):
        raise ValueError("Unexpected pilot candidate IDs")
    jobdir = p+"pilot/jobs/P1_resistance_seed0/"
    files.extend(jobdir+k+".json" for k in records)
    files.append(jobdir+"receipt.json")
    if (HERE/b/"trajectory_pilot/results.json").is_file():
        files.extend(b+"trajectory_pilot/"+n+".json" for n in ("results","lock"))
        for stage in ("strict", "diagnostic"):
            files.extend(f"{b}trajectory_pilot/{stage}/{k}.json" for k in records)
            files.append(f"{b}trajectory_pilot/timings/{stage}_0.json")
    c = "experiments/scaling/"
    files.extend(c+n for n in ("protocol.json","train.py","verify.py","deep_verified.py",
            "cost_probe.py","probe_grid.py","check_depth.py","bridge.py","README.md","cpu_probe/timing.json",
            "pilot/probe_grid.json","pilot/observations.json","pilot/deep_bridge.json","weights/manifest.json"))
    files.extend(c+"cpu_probe/"+n+".json" for n in PROBES)
    files.extend(c+"weights/"+n+".json" for n in (*PROBES[:3],"steep_control_"+PROBES[1]))
    return sorted(files)


def add_evidence(dest):
    directory = dest / "anc"
    bundle = directory / "v2-development-evidence.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
        for name in approved_evidence():
            item = ZipInfo("arxiv_v2/"+name, date_time=(1980,1,1,0,0,0))
            item.compress_type = ZIP_DEFLATED
            z.writestr(item, (HERE/name).read_bytes())
    shutil.copyfile(HERE/"preview-evidence.txt", directory/"v2-development-README.txt")


def source_files(directory):
    return sorted(p for p in directory.rglob("*") if p.is_file() and
                  (p.parent.name == "anc" or p.suffix in {".tex",".bib",".bbl",".pdf"} and p.name != "main.pdf"))


def write_archive(path, base):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode="w") as tar:
            for p in source_files(base):
                data = p.read_bytes()
                info = tarfile.TarInfo(p.relative_to(base).as_posix())
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def compile_tex(directory, support, regenerate):
    env = os.environ.copy()
    env.update(SOURCE_DATE_EPOCH="1796688000", FORCE_SOURCE_DATE="1")
    if support and support.is_dir():
        for k in ("TEXINPUTS","BSTINPUTS"):
            env[k] = str(support.resolve()) + os.pathsep + env.get(k,"")
    tex = ["pdflatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","-file-line-error","main.tex"]
    def run(cmd):
        result = subprocess.run(cmd, cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors="replace")[-6000:])
    run(tex)
    if regenerate:
        run(["bibtex","main"])
        blg = (directory/"main.blg").read_text(encoding="utf-8",errors="replace")
        if "Warning--" in blg:
            raise RuntimeError(blg[-3000:])
    for _ in range(4):
        run(tex)
        log = (directory/"main.log").read_text(encoding="utf-8", errors="replace")
        if not re.search(OUTDATED_LOG,log):
            break
    issues = [line for line in log.splitlines() if re.search(BAD_LOG,line,re.I)]
    if issues:
        raise ValueError("\n".join(issues))
    pages = re.search(r"Output written on .*?\((\d+) pages?,",log,re.S)
    return int(pages.group(1))


def extract(path, target):
    with tarfile.open(path) as archive:
        for m in archive.getmembers():
            if not m.isfile() or Path(m.name).is_absolute() or ".." in Path(m.name).parts:
                raise ValueError(f"Unexpected source archive member: {m.name}")
        archive.extractall(target,filter="data")


def build(args):
    base = args.jcam.resolve()
    out = args.out.resolve()
    if not out.is_relative_to(HERE.resolve()) or out == HERE.resolve():
        raise ValueError("Preview output must be in a separate directory under arxiv_v2")
    out.mkdir(parents=True,exist_ok=True)
    def verify_v1():
        actual = {n:file_hash(base/"dist"/n) for n in V1_DIGESTS}
        if actual != V1_DIGESTS:
            raise ValueError("Submitted v1 artifacts do not match the pinned hashes")
    verify_v1()
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        first = root/"work"
        extract(base/"dist/arxiv-source.tar.gz",first)
        original = source_files(first)
        if any(file_hash(f)!=file_hash(base/"src"/f.relative_to(first)) for f in original):
            raise ValueError("Supplied v1 source differs from the v1 distribution")
        for name in OVERLAY:
            shutil.copyfile(HERE/"overlay"/name, first/name)
        main = first/"main.tex"
        s = main.read_text(encoding="utf-8")
        if s.count(r"\end{frontmatter}")!=1:
            raise ValueError("Expected one frontmatter")
        main.write_text(s.replace(r"\end{frontmatter}", r"\end{frontmatter}"+"\n"+MARK+"\n"),encoding="utf-8")
        add_evidence(first)
        (first/"main.bbl").unlink()
        pages = compile_tex(first,base/"tex-support",True)
        archive = root/(PREFIX+"-source.tar.gz")
        write_archive(archive, first)
        fresh = root/"replay"
        extract(archive,fresh)
        if compile_tex(fresh,base/"tex-support",False) != pages:
            raise ValueError("Archived-source build changed the page count")
        if (fresh/"main.aux").read_bytes() != (first/"main.aux").read_bytes():
            raise ValueError("Archived-source build changed the resolved cross references")
        verify_v1()
        pdfname = PREFIX + ".pdf"
        result = dict(status="development preview; no submission", pages=pages,
                      original_submitted_artifacts=V1_DIGESTS,
                      overlay_sha256={n:file_hash(HERE/"overlay"/n) for n in OVERLAY},
                      evidence_files=len(approved_evidence()),recompiled_aux_sha256=file_hash(fresh/"main.aux"),
                      output_sha256={pdfname:file_hash(fresh/"main.pdf"),archive.name:file_hash(archive)})
        for src,name in ((fresh/"main.pdf",pdfname),(archive,archive.name)):
            src.replace(out/name)
        (out/"build-record.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jcam",type=Path,default=HERE.parents[1]/V1_NAME/"jcam")
    p.add_argument("--out",type=Path,default=HERE/"preview")
    build(p.parse_args())
