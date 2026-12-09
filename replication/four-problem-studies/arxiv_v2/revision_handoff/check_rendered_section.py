"""Verify the generated experiment section. With --typeset, produce its reading copy."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from build_preview import OVERLAY, V1_DIGESTS, V1_NAME, compile_tex, extract, file_hash
from study_figures import NAMES

RUN = ROOT / "full_run"
MANUSCRIPT = RUN / "manuscript"
SECTION = "full-experiments.tex"
TABLES = ("full-assessment", "full-reuse", "full-ranking", "full-scaling")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_sources():
    record = json.loads((MANUSCRIPT / "section-sources.json").read_bytes())
    for key, path in (("section_sha256", MANUSCRIPT / SECTION),
                      ("renderer_sha256", ROOT / "render_full_results.py"),
                      ("graphics_script_sha256", ROOT / "study_figures.py")):
        require(record[key] == file_hash(path), f"Hash mismatch for {path}")
    figures = {name + ".pdf" for name in NAMES}
    require(set(record["figure_sha256"]) == figures, "Unexpected figure roster")
    for name, checksum in record["figure_sha256"].items():
        require(file_hash(MANUSCRIPT / "figures" / name) == checksum, name)
    for name, checksum in record["input_sha256"].items():
        path = (RUN / name).resolve()
        require(path.is_relative_to(RUN) and file_hash(path) == checksum, name)
    section = (MANUSCRIPT / SECTION).read_text(encoding="utf-8")
    require(section.count(r"\begin{table}") == len(TABLES) and
            all(section.count(r"\label{tab:" + name + "}") == 1 for name in TABLES),
            "Experiment table roster differs")
    require(section.count(r"\begin{figure}") == len(NAMES) and
            all(section.count(r"\label{fig:" + name + "}") == 1 for name in NAMES),
            "Experiment figure roster differs")
    return len(record["input_sha256"])


def typeset(jcam):
    archive = jcam / "dist/arxiv-source.tar.gz"
    require(file_hash(archive) == V1_DIGESTS[archive.name], "Original arXiv source archive differs")
    with TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        extract(archive, stage)
        for name in OVERLAY:
            shutil.copyfile(ROOT / "overlay" / name, stage / name)
        shutil.copyfile(ROOT / "overlay/depth-extension.tex", stage / "depth-extension.tex")
        appendix = stage / "quadrature-appendix.tex"
        text = appendix.read_text(encoding="utf-8")
        heading = r"\subsection{Enclosing all arithmetic at a quadrature node}"
        require(text.count(heading) == 1, "Finite-depth proof insertion point changed")
        appendix.write_text(text.replace(heading, "\\input{depth-extension}\n\n" + heading), encoding="utf-8")
        shutil.copyfile(MANUSCRIPT / SECTION, stage / SECTION)
        shutil.copytree(MANUSCRIPT / "figures", stage / "figures", dirs_exist_ok=True)
        experiments = stage / "experiments.tex"
        original = experiments.read_text(encoding="utf-8")
        insertion = r"\input{pilot-experiments}"
        require(original.count(insertion) == 1, "Development overlay insertion point changed")
        experiments.write_text(original.replace(insertion, "\n".join((
            r"\clearpage\phantomsection\label{handoff:start}",
            r"\input{full-experiments}",
            r"\clearpage\phantomsection\label{handoff:after}"))), encoding="utf-8")
        compile_tex(stage, jcam / "tex-support", True)
        aux = (stage / "main.aux").read_text(encoding="utf-8")
        def page(label):
            result = re.search(r"\\newlabel\{handoff:" + label + r"\}\{\{[^}]*\}\{(\d+)\}", aux)
            require(result is not None, f"Missing page label {label}")
            return int(result[1])
        first, last = page("start"), page("after") - 1
        require(first <= last, "The experiment section has no pages")
        wrapper = stage / "extract.tex"
        wrapper.write_text("\n".join((r"\documentclass[a4paper]{article}", r"\usepackage{pdfpages}",
                                      r"\begin{document}", rf"\includepdf[pages={first}-{last}]{{main.pdf}}",
                                      r"\end{document}")), encoding="utf-8")
        result = subprocess.run(["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=batchmode",
                                 wrapper.name], cwd=stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=dict(os.environ, SOURCE_DATE_EPOCH="1796688000", FORCE_SOURCE_DATE="1"))
        if result.returncode:
            raise RuntimeError((stage / "extract.log").read_text(errors="replace")[-3000:])
        target = HERE / "experiment-results.pdf"
        (stage / "extract.pdf").replace(target)
        print(f"Checked LaTeX layout and references; saved {last-first+1} experiment pages to {target}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typeset", action="store_true", help="Compile in an isolated copy and save the experiment pages.")
    parser.add_argument("--jcam", type=Path, default=ROOT.parents[1] / V1_NAME / "jcam")
    args = parser.parse_args()
    print(f"Verified hashes for {verify_sources()} input records, the two rendering programs, four tables and three figures.")
    if args.typeset:
        typeset(args.jcam.resolve())
