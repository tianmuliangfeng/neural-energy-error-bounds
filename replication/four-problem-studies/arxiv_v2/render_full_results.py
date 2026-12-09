"""Generate a candidate manuscript section from the sealed and verified full A/B/C study.

    python -B arxiv_v2/render_full_results.py --check-layout
    python -B arxiv_v2/render_full_results.py --replay-c-and-seal --run-root arxiv_v2/full_run
    python -B arxiv_v2/render_full_results.py --full --run-root arxiv_v2/full_run --out arxiv_v2/full_run/manuscript

The full mode requires the controller's successful verification of all three studies.
It rechecks the sources of the tables and writes only under full_run/manuscript.
The layout test compiles real, smaller development records in a temporary directory.
"""
import argparse
import csv
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import study_figures

HERE = Path(__file__).resolve().parent
EXP = HERE / "experiments"
RUN = HERE / "full_run"
PROBLEMS = ("P1", "P2", "P3", "P4")
WIDTHS = ["1/64", "1/1000", "1/10000"]
MIXED_IMPORT_SCHEMA = "local-colab-kaggle-c-import/1"
ROUTES = {"adaptive": "Adaptive", "shared": "Shared witness", "distance": "FE distance",
          "cold_control": "Cold fixed witness", "gauss": "Floating Gauss"}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(label, caption, heads, rows):
    require(all(len(row) == len(heads) for row in rows), label)
    lines = [r"\begin{table}[!htb]", r"\centering\small",
             r"\caption{" + caption + r"}\label{" + label + "}",
             r"\begin{tabular}{@{}l" + "r" * (len(heads) - 1) + r"@{}}\toprule",
             " & ".join(heads) + r" \\ \midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    return "\n".join([*lines, r"\bottomrule\end{tabular}", r"\end{table}"])


def assessment_table(folder):
    data = records(folder / "route_rounds.csv")
    rounds = sorted({int(r["round"]) for r in data})
    require(rounds and rounds[0] == 1, "Missing first assessment round")
    counts, times = {}, {}
    for route in ROUTES:
        sample = [r for r in data if r["route"] == route]
        first = [r for r in sample if r["round"] == "1"]
        n = sum(int(r["candidates"]) for r in first)
        keys = ("certified", "rejected", "undecided") if route != "gauss" else ("float_accept", "float_reject")
        counts[route] = [sum(int(r[k]) for r in first) for k in keys]
        require(n > 0 and sum(counts[route]) == n, "Missing route decisions")
        times[route] = statistics.median(math.fsum(float(r["seconds"]) for r in sample if int(r["round"]) == rnd)
                                         for rnd in rounds)
    rows = [[ROUTES[route], *counts[route], f"{times[route]:.2f}"] for route in ROUTES if route != "gauss"]
    result = table("tab:full-assessment",
        "Assessment of specified predictors. Counts come from the first round. "
        "Times are medians of the round totals over the problems, in seconds, including witness or reference construction.",
        ["Route", "Certified", "Above tolerance", "Undecided", "Time (s)"], rows)
    check = Counter(r["comparison"] for r in records(folder / "heuristic_check.csv") if r["round"] == "1")
    require(sum(check.values()) == sum(counts["gauss"]), "Incomplete diagnostic comparison")
    after = (f"Floating Gauss accepted {counts['gauss'][0]} fields and rejected {counts['gauss'][1]} "
             f"in {times['gauss']:.2f} seconds by the same timing convention. "
             f"The intersected strict intervals agreed with the Gauss classification on "
             f"{check['agreement']} fields. The counts for false acceptance, false rejection and "
             f"unresolved comparisons were {check['false_accept']}, {check['false_reject']} and "
             f"{check['unresolved']}, respectively. "
             "This diagnostic checks the absolute threshold only.")
    return result + "\n\n" + after


def sharing_costs(folder, posthoc):
    by_problem = {}
    for r in records(folder / "prefix_costs.csv"):
        if r["route"] in ("cold_control", "shared"):
            cell = by_problem.setdefault(r["problem"], {}).setdefault(int(r["n"]), {})
            cell.setdefault(r["route"], []).append(float(r["base_prefix_seconds"]))
    rows = []
    for problem, curve in sorted(by_problem.items()):
        terminal = max(curve)
        def base(n, route):
            return statistics.median(curve[n][route])
        sustained = next((n for n in sorted(curve) if all(base(k,"shared") < base(k,"cold_control")
                         for k in curve if k >= n)), None)
        rows.append([problem, terminal, f"{base(terminal,'cold_control'):.2f}",
                     f"{base(terminal,'shared'):.2f}", str(sustained) if sustained else r"---"])
    result = table("tab:full-reuse",
        "Witness reuse at the same base precision. Columns report the median cumulative time, in seconds, "
        "for the full pool after counting one build per candidate or one shared build per PDE. "
        "The final column gives the first measured prefix from which sharing was faster at every sampled "
        "larger prefix. A dash means none. The shared base clock excludes additional witness enrichment.",
        ["PDE", "Fields", "Cold (s)", "Shared base (s)", "First prefix"], rows)
    bands = Counter(r["sufficient_band"] for r in records(posthoc / "physical_band_check.csv"))
    result += (f"\n\nCombining the independent Fourier compliance enclosure with the physical network integral "
               f"placed {bands['guaranteed_accept']} fields in the sufficient acceptance band "
               f"and {bands['guaranteed_reject']} in the sufficient rejection band of the base witness. "
               f"The remaining {sum(bands.values())-bands['guaranteed_accept']-bands['guaranteed_reject']} "
               "were not assigned to either sufficient band by this post-decision check.")
    return result


def ranking_table(report):
    by_pde = {}
    for group in report["groups"]:
        pde, target = group["problem"], group["target"]
        require(pde in PROBLEMS and target in WIDTHS, "Unknown ranking group")
        require(target not in by_pde.setdefault(pde, {}), "Duplicate ranking group")
        by_pde[pde][target] = group
    rows = []
    for pde, groups in sorted(by_pde.items()):
        require(set(groups) == set(WIDTHS), "Missing ranking target")
        last = groups[WIDTHS[-1]]
        n = last["weights"]
        for target in WIDTHS:
            g = groups[target]
            require(g["weights"] == n and g["pairs"] == math.comb(n, 2), "Ranking denominator")
        rows.append([pde, math.comb(n, 2), *(groups[t]["strictly_ordered"] for t in WIDTHS),
                     len(last["possible_best"])])
    result = table("tab:full-ranking", "Pairs ordered by strict signs of the physical functional difference. "
        "Columns give the counts at successive requested full widths. The final column counts candidates "
        "still consistent with attaining the smallest error at the tightest requested width.",
        ["PDE", "Pairs", "$1/64$", "$10^{-3}$", "$10^{-4}$", "Possible best"], rows)
    checkpoints, diagnostic = Counter(), Counter()
    for groups in by_pde.values():
        checkpoints.update(groups[WIDTHS[-1]]["checkpoint_counts"])
        diagnostic.update(groups[WIDTHS[-1]]["diagnostic_counts"])
    after = (f"Of {sum(checkpoints.values())} successive Adam checkpoint pairs, "
             f"{checkpoints['decreased']} had a certified error decrease, "
             f"{checkpoints['increased']} an increase, and {checkpoints['unseparated']} neither result. "
             f"For the strictly ordered pairs the independent two-mesh Gauss diagnostic gave "
             f"{diagnostic['agrees']} agreeing signs, {diagnostic['disagrees']} conflicting signs "
             f"and {diagnostic['uncertain']} signs inside the diagnostic uncertainty margin.")
    return result + "\n\n" + after


def scaling_table(report):
    rows = []
    require(report["targets"] == WIDTHS, "Unexpected targets in scaling report")
    groups = sorted(report["groups"].items(), key=lambda item: (len(item[0].split("x")), int(item[0].split("x")[0])))
    for key, g in groups:
        dims = [int(x) for x in key.split("x")]
        n = g["width_trials"]
        d = Counter(g["decisions"])
        require(len(set(dims)) == 1 and n == g["absolute_trials"] == sum(d.values()) and
                len(g["hits"]) == 3 and all(0 <= h <= n for h in g["hits"]), "Invalid scaling row")
        rows.append([len(dims), dims[0], n, *g["hits"], d["certified"], d["above_tolerance"], d["undecided"]])
    return table("tab:full-scaling",
        "Width and depth of the frozen networks. Three columns count physical functional integrals "
        "that reached the requested width. The last three count certified, above-tolerance "
        "and undecided results from a separate absolute-error run on the same weights.",
        ["Depth", "Width", "Fields", "$1/64$", "$10^{-3}$", "$10^{-4}$", "Cert.", "Above", "Undec."], rows)


def scaling_stops(files):
    by_method = {}
    elapsed = []
    for path in files:
        r = read(path)
        by_method.setdefault(r["method"], []).append(r)
        elapsed.append(r["trace"]["work"]["seconds"])
    parts = []
    for method, label in (("widths", "integral"), ("absolute", "absolute-error")):
        rows = by_method[method]
        reasons = Counter(r["trace"]["stop_reason"] for r in rows)
        parts.append(f"the {label} run stopped on time in {reasons['time_budget']} of {len(rows)} fields")
    limit = by_method["widths"][0]["max_seconds"]
    return (f"For the nominal {limit:g}-second budget, {parts[0]} and {parts[1]}. "
            f"The largest internal time among these runs was {max(elapsed):.2f} seconds. "
            "An interrupted calculation retained its last complete enclosure.")


def receipt_hashes(run):
    jobs = read(run / "assessment-inputs.json")["C"]
    require(len(jobs) == 228 and all(Path(j).name == j for j in jobs), "Unexpected sealed C roster")
    files = [f"{job}/{method}.json" for job in sorted(jobs) for method in ("absolute", "widths")]
    return {p: digest(run / "scaling" / p) for p in files}


def seal_c(run):
    old = receipt_hashes(run)
    subprocess.run([sys.executable, "-B", str(EXP / "scaling/full_certify.py"), "--replay",
                    "--weights", str(run / "C"), "--receipts", str(run / "scaling")], check=True)
    require(receipt_hashes(run) == old, "C receipts changed during fixed-mesh replay")
    name = run / "scaling/verified-receipt-hashes.json"
    with TemporaryDirectory(dir=name.parent) as tmp:
        p = Path(tmp) / name.name
        p.write_text(json.dumps(old, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        p.replace(name)
    print("Bound 456 C receipt hashes to the successful fixed-mesh replay.")


def scale_analysis(report):
    pairs = report["matched_regularization"]
    require(len(pairs) == 60 and len({tuple(p["group"]) for p in pairs}) == 60, "Scaling matches")
    directions = Counter()
    for pair in pairs:
        lo, hi = (Fraction(pair["regularized_minus_base_error_sq_" + k]) for k in ("lower", "upper"))
        name = "regularized_lower" if hi < 0 else "regularized_higher" if lo > 0 else "unresolved"
        require(lo <= hi and pair["error_order"] == name, "Invalid signed regularization difference")
        directions[name] += 1
    joint = [p for p in pairs if p["base_tightest_hit"] and p["regularized_tightest_hit"]]
    mixed = "execution_provenance" in report
    timed = [p for p in pairs if p["time_ratio_matched_width"] is not None]
    if mixed:
        require(all((p["time_ratio_matched_width"] is not None) ==
                    (p["base_tightest_hit"] and p["regularized_tightest_hit"] and
                     p["base_online_session"] == p["regularized_online_session"]) for p in pairs),
                "Mixed-provider paired times must come from jointly attained widths in one Colab session")
    text = (f"Among the 60 like-for-like resistance-coordinate pairs, physical functional differences "
            f"proved that regularization lowered the true energy error in {directions['regularized_lower']} "
            f"cases and raised it in {directions['regularized_higher']}. "
            f"The remaining {directions['unresolved']} pairs were unresolved. ")
    if joint:
        text += f"Both integrals attained the tightest width in {len(joint)} of 60 pairs. "
        if mixed:
            text += f"Within this group, the two runs shared a Colab session in {len(timed)} of {len(joint)} comparisons. "
        if timed:
            ratio = statistics.median(p["time_ratio_matched_width"] for p in timed)
            text += f"The median regularized-to-unregularized online time ratio on this subset was {ratio:.2f}. "
    else:
        text += "No matched pair reached the tightest integration width in both runs. "
    slopes = [row["conditional_log_cells_log_first_norm_slope"] for row in report["slopes"]
              if row["conditional_log_cells_log_first_norm_slope"] is not None]
    if slopes:
        text += (f"A log--log fit of panel count against the largest first-layer row norm was available in "
                 f"{len(slopes)} groups, with median slope {statistics.median(slopes):.2f}. "
                 "Width varied within each fit, and fits used only attained tight targets.")
    else:
        text += "The attained tight targets supplied no within-group slope estimate for panel count against first-layer row norm."
    return text


def safe_device(text):
    replacements = {"#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    chr(92): r"\textbackslash{}"}
    return "".join(replacements.get(ch,ch) for ch in text)


def hardware_note(run, analysis):
    h = read(run / "training-hardware.json")
    m = read(run / "posthoc/machine_link.json")
    require(h["scope"] == "complete" and m["common_weight_count"] == 192, "Incomplete device provenance")
    counts = h["counts"]
    sources = analysis["training_hardware"]
    for dev in ("cpu", "cuda"):
        require(sum(r["jobs"] for r in sources if r["device"] == dev) == counts[f"C/{dev}/jobs"],
                "Device reports disagree")
    assignments = ", ".join(f"{r['jobs']} on {safe_device(r['model'])}" for r in sources)
    gpu = h.get("gpu_provenance")
    platform_note = ""
    if gpu:
        verified_count = sum(gpu["gpu_models"].values())
        require(verified_count == counts["C/cuda/jobs"], "Training and import GPU counts differ")
        platform_note = (f"The device assignment used calibration on {safe_device(gpu['original_calibration_provider'])}. "
                         f"The {verified_count} GPU jobs were trained on {safe_device(gpu['selected_provider'])}. ")
    if m["same_recorded_cpu_configuration_and_both_serial"]:
        comparison = (f"Assessment and ranking ran serially on the same recorded "
                      f"{safe_device(m['A_execution']['cpu_model'])} configuration.")
    else:
        comparison = (f"Assessment used {safe_device(m['A_execution']['cpu_model'])}, and ranking used "
                      f"{safe_device(m['B_execution']['cpu_model'])} with {m['B_workers']} worker(s). "
                      "The recorded execution configurations differ.")
    interval_note = "Its interval calculations ran on the CPU."
    if "execution_provenance" in analysis:
        p = analysis["execution_provenance"]
        online_cpu = safe_device(p["online_cpu_signature"]["cpu"]["model"])
        replay_cpus = sorted({batch["cpu_signature"]["cpu"]["model"] for batch in p["batches"].values()})
        devices = ", ".join(safe_device(cpu) for cpu in replay_cpus)
        interval_note = (f"The online width runs and absolute-error decisions were timed on Google Colab "
                         f"({online_cpu}). After the decisions, Kaggle CPU workers ({devices}) replayed each "
                         "saved mesh, checked its endpoints and ran the per-field diagnostics. "
                         "Panel-node, derivative-bound box and floating-point Gauss timings for this study "
                         "describe those Kaggle workers. The online times exclude this later work.")
    elif (run / "cloud-C-import.json").is_file():
        cloud = read(run / "cloud-C-import.json")
        require(cloud["schema"] == "local-colab-c-import/1" and cloud["provider"] == "Google Colab" and
                cloud["report_sha256"] == digest(run / "scaling-analysis/full_report.json"),
                "Unverified Colab report")
        cpu = safe_device(cloud["cpu_signature"]["cpu"]["model"])
        interval_note = (f"The integral-width and absolute-error runs used a Google Colab CPU ({cpu}). "
                         "Fixed-mesh replay and per-field diagnostics ran on the same platform "
                         "after the online measurements.")
    return (f"The assessment pool came from {counts['AB/cpu/jobs']} CPU training runs. {comparison} "
            f"The scale study used the following training devices ({assignments}). {platform_note}"
            f"{interval_note}")


def verify_full(run):
    state = read(run / "study-status.json")
    require(state["phase"] == "full_assessments_verified" and
            state["counts"] == {"A_and_B_weights": 192, "C_weights": 228},
            "Full assessments and their fixed-mesh replays have not finished. No section was written.")
    seal = read(run / "assessment-inputs.json")
    candidates = read(run / "AB/candidates.json")
    require(candidates["mode"] == "full" and len(candidates["candidates"]) == 192 and
            digest(run / "AB/candidates.json") == seal["AB"], "Incomplete or unsealed full candidate pool")
    lock = read(run / "assessment/lock.json")
    require(set(lock["groups"]) == set(PROBLEMS) and all(len(g) == 48 for g in lock["groups"].values()) and
            lock["rounds"] == 3 and lock["enrich"] and not lock["smoke_limit"], "Unexpected assessment scope")
    require(receipt_hashes(run) == read(run / "scaling/verified-receipt-hashes.json"),
            "Scaling receipt differs from its fixed-mesh replay")
    c_files = []
    for job, weight_hash in seal["C"].items():
        for method in ("absolute", "widths"):
            path = run / "scaling" / job / (method + ".json")
            r = read(path)
            require(r["field"]["sha256"] == weight_hash == r["trace"]["weights_sha256"] and
                    r["method"] == method and r["max_seconds"] == 120 and r["max_cells"] == 16384,
                    f"Scaling receipt is missing or has the wrong budget or field: {job}")
            c_files.append(path)
    def checked(script, *args):
        command = [sys.executable, "-B", str(EXP / script), *[str(a) for a in args]]
        result = subprocess.run(command, capture_output=True, text=True)
        require(result.returncode == 0, f"{script} failed:\n{result.stderr[-2000:]}")
        return result.stdout
    checked("assessment/full_assess.py", "verify", "--pool", run / "AB", "--out", run / "assessment")
    checked("ranking/pool.py", "verify", "--pool", run / "AB", "--out", run / "ranking")
    checked("assessment/compare_studies.py", "--assessment", run / "assessment", "--ranking", run / "ranking",
            "--out", run / "posthoc")
    checked("assessment/machine_check.py", "--assessment", run / "assessment", "--ranking", run / "ranking",
            "--pool", run / "AB", "--output", run / "posthoc/machine_link.json")
    summary = json.loads(checked("scaling/full_certify.py", "--summary", "--weights", run / "C",
                                 "--receipts", run / "scaling"))
    analysis = read(run / "scaling-analysis/full_report.json")
    require(summary == read(run / "scaling/summary.json") == analysis["full_certification"] and summary["requested_weights"] == 228 and
            summary["expected_full_jobs"] == 228 and summary["counts"] == {"widths": 228, "absolute": 228},
            "Archived and recomputed scaling summaries differ")
    groups = read(run / "ranking/results.json")
    require(len(groups["groups"]) == 12 and all(g["weights"] == 48 for g in groups["groups"]),
            "Unexpected ranking population")
    inputs = [run / p for p in ("training-hardware.json", "posthoc/machine_link.json",
        "assessment-inputs.json", "AB/candidates.json",
        "assessment/lock.json", "assessment/receipt_hashes.json", "assessment/route_rounds.csv",
        "assessment/heuristic_check.csv", "assessment/prefix_costs.csv", "ranking/results.json", "scaling/summary.json",
        "scaling/verified-receipt-hashes.json", "scaling-analysis/full_report.json",
        "posthoc/physical_band_check.csv", "posthoc/cost_context.csv")]
    marker = run / "cloud-C-import.json"
    if marker.exists():
        inputs.append(marker)
    cloud = read(marker) if marker.exists() else {}
    mixed = cloud.get("schema") == MIXED_IMPORT_SCHEMA
    require(mixed == ("execution_provenance" in analysis), "Mixed-provider report and import marker disagree")
    if mixed:
        p = analysis["execution_provenance"]
        require(p == cloud["execution_provenance"] and p["online_provider"] == "Google Colab" and
                p["postprocessing_provider"] == "Kaggle" and
                cloud["report_sha256"] == digest(run / "scaling-analysis/full_report.json"),
                "Unverified mixed-provider C report")
    diagnostics = [run / "scaling-analysis/per_weight" / (job + ".json") for job in sorted(seal["C"])]
    return groups, summary, analysis, scaling_stops(c_files), {
        p.relative_to(run).as_posix(): digest(p) for p in [*inputs, *c_files, *diagnostics]}


SHARED_TEXT = r"""\subsection{Assessing and ranking multiple predictors on one PDE}\label{sec:pilot-sharing}
For each of four previously studied problems we fixed 48 candidates. In the order
$(\alpha,\kappa,f)$ the problems P1 to P4 were $(1/3,8,1)$, $(7/16,40,r)$,
$(1/3,40,1)$ and $(7/16,1/40,r)$, with $r=(1+x+y)^{-1}$.
The pool comprised 16 terminal seed runs, 16 intermediate Adam checkpoints,
eight additional width runs, and eight perturbations of fitted weights per problem.
We applied each route to the same candidates in the same order, starting with fresh
state on each problem and route in each of three rounds. These timings assess
specified predictors and exclude training and replacement.

The adaptive route rebuilt its certificate for each candidate. The shared route
requested $\varepsilon^2/32$ each for the projected witness gap and the network
integral width. An undecided candidate could trigger one tighter witness, reused
thereafter for candidates undecided by the base witness. The cold control rebuilt
the base witness for every candidate. The FE distance route constructed a reference
$z_h$ with verified error $\eta$, aiming for $\eta\leq\varepsilon/4$. It directly
enclosed $\int a|\nabla v-\nabla z_h|^2$ by a materialwise Hermite rule and
expanded the resulting distance interval by $\eta$ using the triangle inequality."""

RANK_TEXT = r"""For pairwise comparisons, equation~\eqref{eq:pair} eliminates the common exact
solution energy. We independently enclosed each physical functional with a
15-second, 2,048-panel budget per predictor and retained the last complete
enclosure at a limit. At each requested width we intersected all enclosures
obtained so far for that predictor. Only disjoint intervals establish a strict
order. A predictor remains a possible minimizer when its lower endpoint does not
exceed the smallest upper endpoint in its pool."""

SCALE_TEXT = r"""\subsection{Network width and depth at a fixed certification budget}\label{sec:pilot-size}
The separate scale study trained 228 fields on the same four development problems
with three seeds per configuration. Widths 4, 8, 16, 32 and 64 had two hidden
layers. For each width we used the physical and resistance coordinates without
regularization, and a resistance-coordinate variant penalizing the squared
Frobenius norm of the first weight matrix with coefficient $10^{-4}$. At depths
three and four we used widths 16 and 32 in resistance coordinates without a
penalty. Training used binary64 arithmetic with a 16-node Gauss rule per axis
on each material, 20,000 Adam steps and up to 500 L-BFGS iterations.
After freezing the coefficients as exact binary rationals, we ran the
physical-integral sweep and absolute-error verifier independently on each field,
with nominal limits of 120 seconds and 16,384 active panels per run.
The \hyperref[app:finite-depth]{finite-depth argument in Appendix~\ref*{app:jets}}
repeats the affine and activation recurrences for each extra hidden layer,
propagating the value and both first derivatives at the nodes. This preserves
the hypotheses of Proposition~\ref{prop:panel-integral}. A narrow integral on its own certifies
neither a small error nor a low end-to-end cost."""


def layout_test():
    a_dir = EXP / "assessment/formal_smoke"
    a = assessment_table(a_dir)
    share = sharing_costs(a_dir, a_dir / "posthoc")
    costs = ranking_cost(a_dir / "posthoc")
    stops = scaling_stops(sorted((EXP / "scaling/full_smoke").glob("*/*.json")))
    b = ranking_table(read(EXP / "ranking/trajectory_pilot/results.json"))
    c = scaling_table(read(EXP / "scaling/full_smoke/summary.json"))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.tex"
        study_figures.from_pilot(path.parent / "figures")
        path.write_text("\n".join([r"\documentclass{article}\usepackage{booktabs,graphicx}",
            r"\setlength{\textwidth}{468pt}\begin{document}", a, share, study_figures.FIGURES[0], b,
            costs, study_figures.FIGURES[1], c, stops, study_figures.FIGURES[2], r"\end{document}"]), encoding="utf-8")
        subprocess.run(["pdflatex", "-halt-on-error", "-no-shell-escape", "-interaction=batchmode", "main.tex"],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        log = path.with_suffix(".log").read_text(errors="replace")
        require("Overfull" not in log, "A development example table overflowed the page")
    print("Four tables and three vector figures typeset from actual development receipts. No full-study results generated.")


def ranking_cost(posthoc):
    comparisons = [r for r in records(posthoc / "cost_context.csv")
                   if r["absolute_route"] == "adaptive" and r["target"] == WIDTHS[-1]]
    require(comparisons and len({r["problem"] for r in comparisons}) == len(comparisons) and
            all(int(r["ranking_workers"]) == 1 for r in comparisons), "Missing serial comparison")
    rank = math.fsum(float(r["rank_checkpoint_seconds_sum"]) for r in comparisons)
    times = [list(map(float,r["abs_seconds_by_round"].split("|"))) for r in comparisons]
    median = statistics.median(math.fsum(v) for v in zip(*times, strict=True))
    return (f"The single-worker physical-integral sweeps accumulated {rank:.2f} seconds to the final "
            f"checkpoint across the pool. Assessing every field by the adaptive absolute-error route "
            f"took {median:.2f} seconds by median round total. The first time sums the individual "
            "integrator clocks and excludes the diagnostic, pair enumeration and process startup. "
            "The two procedures answer different questions.")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--check-layout", action="store_true")
    mode.add_argument("--replay-c-and-seal", action="store_true")
    args.add_argument("--run-root", type=Path, default=RUN)
    args.add_argument("--out", type=Path, help="Separate manuscript directory under the run root")
    options = args.parse_args()
    run = options.run_root.resolve()
    if options.check_layout:
        layout_test()
        return
    if options.replay_c_and_seal:
        seal_c(run)
        return
    destination = (options.out or run / "manuscript").resolve()
    require(destination.is_relative_to(run) and destination != run, "Use a separate directory under the run root")
    groups, summary, analysis, stops, hashes = verify_full(run)
    text = "\n\n".join([SHARED_TEXT, assessment_table(run / "assessment"),
                       sharing_costs(run / "assessment", run / "posthoc"), study_figures.FIGURES[0],
                       RANK_TEXT, ranking_table(groups), ranking_cost(run / "posthoc"), study_figures.FIGURES[1],
                       SCALE_TEXT, hardware_note(run, analysis), scaling_table(summary), stops, scale_analysis(analysis),
                       study_figures.scaling_figure(mixed="execution_provenance" in analysis)]) + "\n"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        staging = Path(tmp)
        study_figures.from_full(run, staging / "figures", groups)
        figures = sorted((staging / "figures").glob("*.pdf"))
        src = staging / "full-experiments.tex"
        src.write_text(text, encoding="utf-8", newline="\n")
        source_record = dict(section_sha256=digest(src), renderer_sha256=digest(Path(__file__)),
                             graphics_script_sha256=digest(Path(study_figures.__file__)),
                             figure_sha256={p.name:digest(p) for p in figures}, input_sha256=hashes)
        record = Path(tmp) / "section-sources.json"
        record.write_text(json.dumps(source_record, indent=2) + "\n", encoding="utf-8")
        (destination / "figures").mkdir(exist_ok=True)
        for p in figures:
            p.replace(destination / "figures" / p.name)
        for p in (record, src):
            p.replace(destination / p.name)
    print(destination / "full-experiments.tex")


if __name__ == "__main__":
    main()
