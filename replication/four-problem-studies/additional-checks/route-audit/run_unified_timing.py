"""Run a unified, cold, serial, cyclically rotated 3-round timing study covering
all six strict assessment routes (plus the floating-point Gauss diagnostic) on
the frozen four-problem candidate pool, pinned to Performance (P) cores on
Windows hybrid CPUs with EcoQoS throttling disabled, verifying exact equivalence
against the archived receipts outside the timed region."""
from argparse import ArgumentParser
from collections import Counter
import ctypes
from datetime import datetime, timedelta
from fractions import Fraction as Q
import json
from math import fsum
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter, process_time

OUT_DEFAULT = Path(__file__).resolve().parent
V2 = OUT_DEFAULT.parents[1]
os.environ.setdefault("V2_ANC", str(V2 / "src" / "anc"))
sys.path[:0] = [str(V2 / "experiments" / "assessment"), str(V2), str(V2 / "experiments" / "ranking")]

from baseline import ARCHIVES
import full_assess
from hardware import environment
import trial
from completion_cert import certify_file, decode
from completion_fem import get_witness
from completion_load import sqrt_upper
from distance import BITS, Reference
from phase5_certify import decision
from phase5_data import DiffusionCase

load = full_assess.load
digest = full_assess.digest
need = full_assess.need

ROUTES = (
    "adaptive",
    "shared",
    "distance",
    "gauss",
    "cold_control",
    "matched_distance",
    "cached_adaptive",
)
STRICT_ROUTES = tuple(r for r in ROUTES if r != "gauss")
ROUNDS = 3
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000

# Nominal full-speed P-core seconds on i5-12500H for live weighted ETA only.
NOMINAL_SECONDS = {
    ("P1", "adaptive"): 25.5, ("P1", "shared"): 25.3, ("P1", "distance"): 26.2,
    ("P1", "gauss"): 0.6, ("P1", "cold_control"): 32.0,
    ("P1", "matched_distance"): 37.6, ("P1", "cached_adaptive"): 22.0,
    ("P2", "adaptive"): 37.3, ("P2", "shared"): 47.2, ("P2", "distance"): 42.3,
    ("P2", "gauss"): 0.6, ("P2", "cold_control"): 50.7,
    ("P2", "matched_distance"): 54.0, ("P2", "cached_adaptive"): 38.0,
    ("P3", "adaptive"): 46.9, ("P3", "shared"): 46.7, ("P3", "distance"): 51.5,
    ("P3", "gauss"): 0.6, ("P3", "cold_control"): 53.8,
    ("P3", "matched_distance"): 68.0, ("P3", "cached_adaptive"): 45.5,
    ("P4", "adaptive"): 143.7, ("P4", "shared"): 150.3, ("P4", "distance"): 188.6,
    ("P4", "gauss"): 1.8, ("P4", "cold_control"): 175.6,
    ("P4", "matched_distance"): 248.0, ("P4", "cached_adaptive"): 140.0,
}


def _win32_kernel():
    import ctypes.wintypes as w
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = w.HANDLE
    k32.GetCurrentThread.restype = w.HANDLE
    k32.GetCurrentProcessorNumber.restype = w.DWORD
    k32.SetProcessAffinityMask.argtypes = [w.HANDLE, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = w.BOOL
    k32.GetProcessAffinityMask.argtypes = [
        w.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
    ]
    k32.GetProcessAffinityMask.restype = w.BOOL
    k32.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
    k32.SetPriorityClass.restype = w.BOOL
    k32.GetPriorityClass.argtypes = [w.HANDLE]
    k32.GetPriorityClass.restype = w.DWORD
    k32.SetProcessInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k32.SetProcessInformation.restype = w.BOOL
    k32.SetThreadInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k32.SetThreadInformation.restype = w.BOOL
    k32.SetThreadExecutionState.argtypes = [w.DWORD]
    k32.SetThreadExecutionState.restype = w.DWORD
    return k32, w


def power_snapshot():
    if sys.platform != "win32":
        return dict(cpu=None, ac_line=None, battery_percent=None, battery_saver=None)
    k32, w = _win32_kernel()

    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", w.DWORD),
            ("BatteryFullLifeTime", w.DWORD),
        ]

    sps = SystemPowerStatus()
    ok = bool(k32.GetSystemPowerStatus(ctypes.byref(sps)))
    return dict(
        cpu=int(k32.GetCurrentProcessorNumber()),
        ac_line=int(sps.ACLineStatus) if ok else None,
        battery_percent=int(sps.BatteryLifePercent) if ok else None,
        battery_saver=int(sps.SystemStatusFlag) if ok else None,
    )


def pin_performance_cores():
    """Bind the process to the highest-EfficiencyClass (P-core) logical CPUs,
    raise priority to ABOVE_NORMAL, disable Windows EcoQoS throttling on both
    process and main thread, and request active system execution (no sleep)."""
    if sys.platform != "win32":
        return dict(platform=sys.platform, applied=False)
    k32, w = _win32_kernel()

    class CPUSet(ctypes.Structure):
        _fields_ = [
            ("Id", w.DWORD),
            ("Group", w.WORD),
            ("LogicalProcessorIndex", ctypes.c_ubyte),
            ("CoreIndex", ctypes.c_ubyte),
            ("LastLevelCacheIndex", ctypes.c_ubyte),
            ("NumaNodeIndex", ctypes.c_ubyte),
            ("EfficiencyClass", ctypes.c_ubyte),
            ("AllFlags", ctypes.c_ubyte),
            ("Reserved", w.DWORD),
            ("AllocationTag", ctypes.c_uint64),
        ]

    class SystemCPUSetInfo(ctypes.Structure):
        _fields_ = [("Size", w.DWORD), ("Type", ctypes.c_int), ("CpuSet", CPUSet)]

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", w.ULONG), ("ControlMask", w.ULONG), ("StateMask", w.ULONG)]

    size = w.ULONG(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), 0, 0)
    need(size.value > 0, "GetSystemCpuSetInformation failed")
    buf = (ctypes.c_ubyte * size.value)()
    need(bool(k32.GetSystemCpuSetInformation(buf, size.value, ctypes.byref(size), 0, 0)),
         "GetSystemCpuSetInformation read failed")
    off = 0
    cpus = []
    while off < size.value:
        item = SystemCPUSetInfo.from_buffer(buf, off)
        if item.Type == 0:
            cpus.append((
                int(item.CpuSet.LogicalProcessorIndex),
                int(item.CpuSet.CoreIndex),
                int(item.CpuSet.EfficiencyClass),
            ))
        off += item.Size

    max_ec = max(ec for _, _, ec in cpus)
    p_cpus = sorted(lp for lp, _, ec in cpus if ec == max_ec)
    e_cpus = sorted(lp for lp, _, ec in cpus if ec < max_ec)
    target_mask = sum(1 << lp for lp in p_cpus)

    h_proc = k32.GetCurrentProcess()
    h_thr = k32.GetCurrentThread()
    need(bool(k32.SetProcessAffinityMask(h_proc, target_mask)), "SetProcessAffinityMask failed")
    proc_mask, sys_mask = ctypes.c_size_t(), ctypes.c_size_t()
    need(bool(k32.GetProcessAffinityMask(h_proc, ctypes.byref(proc_mask), ctypes.byref(sys_mask))),
         "GetProcessAffinityMask failed")
    need(proc_mask.value == target_mask,
         f"Affinity mask mismatch: got {hex(proc_mask.value)}, expected {hex(target_mask)}")

    pri_ok = bool(k32.SetPriorityClass(h_proc, ABOVE_NORMAL_PRIORITY_CLASS))
    pri_val = int(k32.GetPriorityClass(h_proc))

    # ProcessPowerThrottling=4, ThreadPowerThrottling=3; ControlMask=EXECUTION_SPEED(1), StateMask=0.
    ppt = PowerThrottlingState(1, 1, 0)
    proc_throttle_off = bool(k32.SetProcessInformation(h_proc, 4, ctypes.byref(ppt), ctypes.sizeof(ppt)))
    tpt = PowerThrottlingState(1, 1, 0)
    thr_throttle_off = bool(k32.SetThreadInformation(h_thr, 3, ctypes.byref(tpt), ctypes.sizeof(tpt)))

    # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001).
    prev_es = int(k32.SetThreadExecutionState(0x80000000 | 0x00000001))

    return dict(
        applied=True,
        max_efficiency_class=max_ec,
        p_cpus=p_cpus,
        e_cpus=e_cpus,
        affinity_mask=hex(proc_mask.value),
        system_affinity_mask=hex(sys_mask.value),
        priority_set_ok=pri_ok,
        priority_class=hex(pri_val),
        process_power_throttling_disabled=proc_throttle_off,
        thread_power_throttling_disabled=thr_throttle_off,
        execution_state_ok=prev_es != 0,
    )


class MatchedReference(Reference):
    def __init__(self, a, k, snapshot):
        self.case = DiffusionCase(a, k, ())
        self.solve = snapshot
        self.eta = sqrt_upper(snapshot["upper_sq"], BITS)
        self.degrees = tuple(snapshot["degrees"])
        self._patches = {}


def cached_adaptive_route(paths):
    trial.reset()
    shared = {}
    rows = []
    start = perf_counter()
    first_sha = trial.digest(paths[0])
    spec = json.loads(paths[0].read_bytes())
    a, k, load_name = Q(spec["interface"]), Q(spec["kappa"]), spec["load"]
    keep = (
        "weights_sha256", "lower_sq", "upper_sq",
        "F_lower", "F_upper", "C_lower", "C_upper",
        "oscillation", "D", "U", "decision", "degrees",
        "load_degree", "nodes", "panels", "f_seconds", "c_seconds",
        "stop_reason",
    )
    for path in paths:
        begin = perf_counter()
        meta = json.loads(path.read_bytes())
        need((Q(meta["interface"]), Q(meta["kappa"]), meta["load"]) == (a, k, load_name),
             "Only predictors of one physical PDE may share fields")
        raw = certify_file(path, cache=shared)
        row = {key: raw[key] for key in keep if key in raw}
        row["seconds"] = perf_counter() - begin
        row["weight"] = path.name
        row["prefix_seconds"] = perf_counter() - start
        rows.append(row)
    return dict(
        route="cached_adaptive",
        total_seconds=perf_counter() - start,
        first_weight_sha256=first_sha,
        rows=rows,
        builds=[],
    )


def matched_distance_route(paths):
    trial.reset()
    start = perf_counter()
    a, k, load_name, *_ = decode(paths[0])
    degree = 0 if load_name == "constant" else 8
    model = get_witness(a, k, load_name, degree)
    base_snap = model.current()
    while base_snap["eta_sq"] > trial.TARGET and model.refine(trial.DEGREE_CAP):
        base_snap = model.current()
    base_ref = MatchedReference(a, k, base_snap)
    builds = [dict(
        **trial.portable_ref(base_snap),
        before_network=0,
        role="base",
        target_gap=trial.TARGET,
        reached=base_snap["eta_sq"] <= trial.TARGET,
        primal_dofs=base_snap["primal_dofs"],
        flux_dofs=base_snap["flux_dofs"],
        eta=base_ref.eta,
        seconds=perf_counter() - start,
    )]
    extra_ref = None
    rows = []
    for index, path in enumerate(paths):
        t = perf_counter()
        aa, kk, ll, net, coord, sha = decode(path)
        need((aa, kk, ll) == (a, k, load_name), "Mixed reference PDEs")
        base = base_ref.assess(net, coord, trial.TARGET, trial.CAP, trial.TOL)
        base_seconds = perf_counter() - t
        enrichment_seconds = 0.0
        stages = [base]
        if base["decision"] == "undecided":
            extra_start = perf_counter()
            if extra_ref is None:
                extra_snap = model.current()
                while extra_snap["eta_sq"] > trial.TARGET / 16 and model.refine(12):
                    extra_snap = model.current()
                extra_ref = MatchedReference(a, k, extra_snap)
                builds.append(dict(
                    **trial.portable_ref(extra_snap),
                    before_network=index,
                    role="enriched",
                    target_gap=trial.TARGET / 16,
                    reached=extra_snap["eta_sq"] <= trial.TARGET / 16,
                    primal_dofs=extra_snap["primal_dofs"],
                    flux_dofs=extra_snap["flux_dofs"],
                    eta=extra_ref.eta,
                    seconds=perf_counter() - extra_start,
                ))
            stages.append(extra_ref.assess(net, coord, trial.TARGET, trial.CAP, trial.TOL))
            enrichment_seconds = perf_counter() - extra_start
        lo = max(s["lower_sq"] for s in stages)
        hi = min(s["upper_sq"] for s in stages)
        row = dict(
            base=base,
            base_decision=base["decision"],
            base_lower_sq=base["lower_sq"],
            base_upper_sq=base["upper_sq"],
            base_seconds=base_seconds,
            enrichment_seconds=enrichment_seconds,
            lower_sq=lo,
            upper_sq=hi,
            decision=decision(lo, hi, trial.TOL),
            nodes=sum(s["nodes"] for s in stages),
            panels=sum(s["panels"] for s in stages),
            weight=path.name,
            weights_sha256=sha,
        )
        if len(stages) == 2:
            row["enriched"] = stages[1]
            row["enriched_lower_sq"] = stages[1]["lower_sq"]
            row["enriched_upper_sq"] = stages[1]["upper_sq"]
        row["seconds"] = perf_counter() - t
        row["prefix_seconds"] = perf_counter() - start
        rows.append(row)
    return dict(rows=rows, builds=builds, total_seconds=perf_counter() - start)


def run_worker(route, pool, problem, lock):
    sched = pin_performance_cores()
    snap0 = power_snapshot()
    need(not sched.get("p_cpus") or snap0["cpu"] in sched["p_cpus"],
         f"Worker started outside P-cores: cpu={snap0['cpu']}, p_cpus={sched.get('p_cpus')}")
    cpu_t0 = process_time()
    wall_t0 = perf_counter()
    if route in full_assess.ROUTES:
        outcome = full_assess.worker(route, pool, problem, lock)
    else:
        manifest = load(pool / "candidates.json")["candidates"]
        paths = [pool / manifest[i]["path"] for i in lock["groups"][problem]]
        if route == "cached_adaptive":
            outcome = cached_adaptive_route(paths)
        elif route == "matched_distance":
            outcome = matched_distance_route(paths)
        else:
            raise ValueError(f"Unknown route: {route}")
        for i, row in zip(lock["groups"][problem], outcome["rows"], strict=True):
            need(row["weights_sha256"] == lock["weights"][i], f"Input changed during timed trial: {i}")
            row["candidate"] = i
    wall_dt = perf_counter() - wall_t0
    cpu_dt = process_time() - cpu_t0
    snap1 = power_snapshot()
    outcome["scheduling"] = dict(
        affinity_mask=sched.get("affinity_mask"),
        p_cpus=sched.get("p_cpus"),
        priority_class=sched.get("priority_class"),
        process_power_throttling_disabled=sched.get("process_power_throttling_disabled"),
        thread_power_throttling_disabled=sched.get("thread_power_throttling_disabled"),
        cpu_start=snap0["cpu"],
        cpu_end=snap1["cpu"],
        ac_line_start=snap0["ac_line"],
        ac_line_end=snap1["ac_line"],
        battery_percent_end=snap1["battery_percent"],
        battery_saver_start=snap0["battery_saver"],
        battery_saver_end=snap1["battery_saver"],
        process_cpu_seconds=cpu_dt,
        wrapper_wall_seconds=wall_dt,
        cpu_utilization=(cpu_dt / wall_dt) if wall_dt > 0 else None,
    )
    return outcome


def make_lock(pool, orig_assessment, rounds, sched_info):
    rows, groups = full_assess.select(pool, 0)
    orig_lock = load(orig_assessment / "lock.json")
    need(groups == orig_lock["groups"], "Candidate groups differ from archived assessment lock")
    need({i: rows[i]["sha256"] for g in groups.values() for i in g} == orig_lock["weights"],
         "Candidate hashes differ from archived assessment lock")
    here = V2 / "experiments" / "assessment"
    files = [
        Path(__file__).resolve(),
        here / "full_assess.py",
        here / "trial.py",
        here / "distance.py",
        here / "full_protocol.json",
        V2 / "experiments" / "ranking" / "pool.py",
        V2 / "baseline.py",
        V2 / "hardware.py",
    ]
    schedule = []
    for rnd in range(1, rounds + 1):
        for j, p in enumerate(groups):
            offset = (rnd - 1 + j) % len(ROUTES)
            schedule.extend([rnd, p, r] for r in ROUTES[offset:] + ROUTES[:offset])
    return dict(
        schema=2,
        purpose="Unified 3-round serial cyclically rotated timing of all six strict assessment routes plus Gauss diagnostic on the frozen 192-predictor pool, pinned to Performance (P) cores with EcoQoS power throttling disabled.",
        routes=list(ROUTES),
        rounds=rounds,
        enrich=True,
        scheduling_policy=dict(
            affinity_mask=sched_info.get("affinity_mask"),
            p_cpus=sched_info.get("p_cpus"),
            priority_class=sched_info.get("priority_class"),
            process_power_throttling_disabled=sched_info.get("process_power_throttling_disabled"),
            thread_power_throttling_disabled=sched_info.get("thread_power_throttling_disabled"),
        ),
        schedule=schedule,
        groups=groups,
        weights=orig_lock["weights"],
        original_assessment_lock_sha256=digest(orig_assessment / "lock.json"),
        source_hashes={p.relative_to(V2).as_posix(): digest(p) for p in files},
        input_hashes={p: digest(pool / p) for p in ("registration/lock.json", "pool.json", "candidates.json")},
        baseline_archive_hashes=ARCHIVES,
    )


def reference_receipt_path(orig_assessment, route_audit_results, problem, route):
    if route in full_assess.ROUTES:
        return orig_assessment / "receipts" / f"r1_{problem}_{route}.json"
    return route_audit_results / f"{problem}_{route}.json"


def verify_against_archive(data, orig_assessment, route_audit_results):
    problem, route = data["problem"], data["route"]
    ref_path = reference_receipt_path(orig_assessment, route_audit_results, problem, route)
    ref = load(ref_path)
    need(len(data["rows"]) == len(ref["rows"]) == 48, f"Row count mismatch on {problem} {route}")
    for cur, old in zip(data["rows"], ref["rows"], strict=True):
        need(cur["candidate"] == old["candidate"], f"Candidate mismatch on {problem} {route}")
        need(cur["weights_sha256"] == old["weights_sha256"], f"Weight hash mismatch on {cur['candidate']}")
        need(cur["nodes"] == old["nodes"], f"Nodes mismatch on {problem} {route} {cur['candidate']}")
        need(cur["decision"] == old["decision"], f"Decision mismatch on {problem} {route} {cur['candidate']}")
        if route == "gauss":
            need(cur["approx_distance"] == old["approx_distance"],
                 f"Gauss approx_distance mismatch on {problem} {cur['candidate']}")
        else:
            need(Q(cur["lower_sq"]) == Q(old["lower_sq"]) and Q(cur["upper_sq"]) == Q(old["upper_sq"]),
                 f"Endpoint mismatch on {problem} {route} {cur['candidate']}")
    if route == "matched_distance":
        shared_ref = load(orig_assessment / "receipts" / f"r1_{problem}_shared.json")
        need_enriched = any("enriched" in r for r in data["rows"])
        expected_builds = 2 if need_enriched else 1
        need(len(data["builds"]) == expected_builds, f"Build count mismatch on {problem} matched_distance")
        for b in data["builds"]:
            archived = next(x for x in shared_ref["builds"] if x["role"] == b["role"])
            need(b["field"] == archived["field"], f"Matched witness field mismatch on {problem} {b['role']}")
            for key in ("primal_score", "dual_energy", "upper_sq", "oscillation"):
                need(Q(b[key]) == Q(archived[key]), f"Matched witness {key} mismatch on {problem} {b['role']}")


def audit_unit(out, lock, orig_assessment, route_audit_results, rnd, p, route):
    data = full_assess.audit_receipt(out, lock, rnd, p, route)
    policy = lock["scheduling_policy"]
    sc = data["scheduling"]
    need(sc["affinity_mask"] == policy["affinity_mask"],
         f"Wrong affinity on r{rnd} {p} {route}: {sc['affinity_mask']}")
    if policy.get("p_cpus"):
        need(sc["cpu_start"] in policy["p_cpus"] and sc["cpu_end"] in policy["p_cpus"],
             f"Non-P-core CPU recorded on r{rnd} {p} {route}: {sc['cpu_start']}->{sc['cpu_end']}")
    if route == "matched_distance":
        for r in data["rows"]:
            bl, bh = Q(r["base_lower_sq"]), Q(r["base_upper_sq"])
            l, h = Q(r["lower_sq"]), Q(r["upper_sq"])
            need(bl <= l <= h <= bh and decision(bl, bh, trial.TOL) == r["base_decision"], r["candidate"])
    verify_against_archive(data, orig_assessment, route_audit_results)
    return data


def first_persistent_prefix(cold_med, shared_med, sizes):
    for idx, n in enumerate(sizes):
        if all(shared_med[m] < cold_med[m] for m in sizes[idx:]):
            return n
    return None


def summarize(out, lock, orig_assessment, route_audit_results, create):
    aggregate, prefixes, misclass, rows_by_run = [], [], [], {}
    sources, utils, ac_flags, saver_flags = {}, [], [], []
    for rnd, p, route in lock["schedule"]:
        d = audit_unit(out, lock, orig_assessment, route_audit_results, rnd, p, route)
        sources[f"r{rnd}_{p}_{route}.json"] = digest(out / "receipts" / f"r{rnd}_{p}_{route}.json")
        sc = d["scheduling"]
        if sc.get("cpu_utilization") is not None:
            utils.append(sc["cpu_utilization"])
        ac_flags.extend([sc.get("ac_line_start"), sc.get("ac_line_end")])
        saver_flags.extend([sc.get("battery_saver_start"), sc.get("battery_saver_end")])
        rows = d["rows"]
        rows_by_run[rnd, p, route] = rows
        counts = Counter(r["decision"] for r in rows)
        extra = [b for b in d["builds"] if b.get("role") == "enriched"]
        need(len(extra) <= 1, f"Expected at most one enriched witness for {rnd} {p} {route}")
        base_clock = d["total_seconds"] - fsum(r.get("enrichment_seconds", 0.0) for r in rows)
        sizes = sorted({len(rows), *(i for i in (1, 2, 4, 8, 16, 32) if i <= len(rows))})
        for n in sizes:
            rec = rows[n - 1]
            cumulative = rec["prefix_seconds"]
            base_cumulative = cumulative - fsum(i.get("enrichment_seconds", 0.0) for i in rows[:n])
            prefixes.append(dict(
                round=rnd, problem=p, route=route, n=n,
                prefix_seconds=cumulative,
                base_prefix_seconds=base_cumulative,
                cumulative_nodes=sum(i["nodes"] for i in rows[:n]),
            ))
        aggregate.append(dict(
            round=rnd, problem=p, route=route, candidates=len(rows),
            certified=counts["certified"], rejected=counts["above_tolerance"], undecided=counts["undecided"],
            float_accept=counts["accept"], float_reject=counts["reject"],
            seconds=d["total_seconds"], base_seconds=base_clock,
            builds=len(d["builds"]), build_seconds=fsum(b["seconds"] for b in d["builds"]),
            enriched_builds=len(extra), enrichment_uses=sum("enriched_lower_sq" in r for r in rows),
            base_undecided=sum(r.get("base_decision") == "undecided" for r in rows),
            nodes=sum(r["nodes"] for r in rows), panels=sum(r.get("panels", 0) for r in rows),
            cpu_start=sc.get("cpu_start"), cpu_end=sc.get("cpu_end"),
            process_cpu_seconds=sc.get("process_cpu_seconds"),
            cpu_utilization=sc.get("cpu_utilization"),
        ))

    for rnd in range(1, lock["rounds"] + 1):
        for p, ids in lock["groups"].items():
            for j, i in enumerate(ids):
                row = {r: rows_by_run[rnd, p, r][j] for r in ROUTES}
                sh, cold = row["shared"], row["cold_control"]
                need((sh["base_lower_sq"], sh["base_upper_sq"], sh["base_decision"], sh["nodes"]) ==
                     (cold["lower_sq"], cold["upper_sq"], cold["decision"], cold["nodes"]),
                     f"Base control mismatch {i}")
                lo = max(Q(row[r]["lower_sq"]) for r in STRICT_ROUTES)
                hi = min(Q(row[r]["upper_sq"]) for r in STRICT_ROUTES)
                need(lo <= hi, f"Disjoint strict assessments {i}")
                absolute = "pass" if hi <= trial.TOL ** 2 else "fail" if lo > trial.TOL ** 2 else "undecided"
                gaussian = row["gauss"]["decision"]
                if absolute == "undecided":
                    check = "unresolved"
                elif (absolute == "pass") == (gaussian == "accept"):
                    check = "agreement"
                else:
                    check = "false_accept" if gaussian == "accept" else "false_reject"
                misclass.append(dict(
                    round=rnd, problem=p, candidate=i,
                    lower_sq=str(lo), upper_sq=str(hi),
                    absolute=absolute, floating=gaussian, comparison=check,
                ))

    medians = []
    for p in lock["groups"]:
        for r in ROUTES:
            sample = [s for s in aggregate if s["problem"] == p and s["route"] == r]
            medians.append(dict(
                problem=p, route=r, rounds=len(sample),
                median_seconds=statistics.median(s["seconds"] for s in sample),
                median_base_seconds=statistics.median(s["base_seconds"] for s in sample),
                median_build_seconds=statistics.median(s["build_seconds"] for s in sample),
                min_seconds=min(s["seconds"] for s in sample),
                max_seconds=max(s["seconds"] for s in sample),
            ))

    round_totals = []
    route_summary = {}
    for r in ROUTES:
        r_secs, r_base, r_build, r_pct = [], [], [], []
        for rnd in range(1, lock["rounds"] + 1):
            sample = [s for s in aggregate if s["round"] == rnd and s["route"] == r]
            sec = fsum(s["seconds"] for s in sample)
            bsec = fsum(s["base_seconds"] for s in sample)
            bld = fsum(s["build_seconds"] for s in sample)
            pct = (100.0 * bld / sec) if sec > 0 else 0.0
            r_secs.append(sec)
            r_base.append(bsec)
            r_build.append(bld)
            r_pct.append(pct)
            round_totals.append(dict(
                round=rnd, route=r,
                candidates=sum(s["candidates"] for s in sample),
                certified=sum(s["certified"] for s in sample),
                above_tolerance=sum(s["rejected"] for s in sample),
                undecided=sum(s["undecided"] for s in sample),
                float_accept=sum(s["float_accept"] for s in sample),
                float_reject=sum(s["float_reject"] for s in sample),
                nodes=sum(s["nodes"] for s in sample),
                panels=sum(s["panels"] for s in sample),
                seconds=sec, base_seconds=bsec, build_seconds=bld, build_pct=pct,
            ))
        r1 = [s for s in aggregate if s["round"] == 1 and s["route"] == r]
        route_summary[r] = dict(
            candidates=sum(s["candidates"] for s in r1),
            certified=sum(s["certified"] for s in r1),
            above_tolerance=sum(s["rejected"] for s in r1),
            undecided=sum(s["undecided"] for s in r1),
            float_accept=sum(s["float_accept"] for s in r1),
            float_reject=sum(s["float_reject"] for s in r1),
            nodes=sum(s["nodes"] for s in r1),
            panels=sum(s["panels"] for s in r1),
            round_seconds=r_secs,
            median_seconds=statistics.median(r_secs),
            min_seconds=min(r_secs),
            max_seconds=max(r_secs),
            round_build_seconds=r_build,
            median_build_seconds=statistics.median(r_build),
            round_build_pct=r_pct,
            median_build_pct=statistics.median(r_pct),
        )

    sizes = [1, 2, 4, 8, 16, 32, 48]
    reuse_table = {}
    for p in lock["groups"]:
        cold_med = {
            n: statistics.median(x["prefix_seconds"] for x in prefixes if x["problem"] == p and x["route"] == "cold_control" and x["n"] == n)
            for n in sizes
        }
        shared_med = {
            n: statistics.median(x["base_prefix_seconds"] for x in prefixes if x["problem"] == p and x["route"] == "shared" and x["n"] == n)
            for n in sizes
        }
        reuse_table[p] = dict(
            fields=len(lock["groups"][p]),
            cold_median_seconds=cold_med[48],
            shared_base_median_seconds=shared_med[48],
            first_prefix=first_persistent_prefix(cold_med, shared_med, sizes),
            cold_prefix_medians=cold_med,
            shared_base_prefix_medians=shared_med,
        )

    adaptive_vs_cached = {}
    for p in lock["groups"]:
        a_row = next(m for m in medians if m["problem"] == p and m["route"] == "adaptive")
        c_row = next(m for m in medians if m["problem"] == p and m["route"] == "cached_adaptive")
        adaptive_vs_cached[p] = dict(
            adaptive_median_seconds=a_row["median_seconds"],
            cached_adaptive_median_seconds=c_row["median_seconds"],
            diff_seconds=c_row["median_seconds"] - a_row["median_seconds"],
        )

    prefix_medians_four_pde = {}
    for r in ROUTES:
        by_n = {}
        for n in sizes:
            round_sums = [
                fsum(x["prefix_seconds"] for x in prefixes if x["round"] == rnd and x["route"] == r and x["n"] == n)
                for rnd in range(1, lock["rounds"] + 1)
            ]
            by_n[str(n)] = dict(round_sums=round_sums, median=statistics.median(round_sums))
        prefix_medians_four_pde[r] = by_n

    summary = dict(
        protocol_sha256=digest(out / "lock.json"),
        original_assessment_lock_sha256=lock["original_assessment_lock_sha256"],
        hardware=load(out / "hardware.json"),
        scheduling_policy=lock["scheduling_policy"],
        scheduling_audit=dict(
            units_verified=len(lock["schedule"]),
            all_pinned_to_p_cores=True,
            all_on_ac_power=all(x == 1 for x in ac_flags if x is not None),
            any_battery_saver=any(x == 1 for x in saver_flags if x is not None),
            cpu_utilization_min=min(utils) if utils else None,
            cpu_utilization_median=statistics.median(utils) if utils else None,
            cpu_utilization_max=max(utils) if utils else None,
        ),
        rounds=lock["rounds"],
        routes=list(ROUTES),
        all_archived_receipts_matched=True,
        route_totals=route_summary,
        reuse_table=reuse_table,
        adaptive_vs_cached_by_problem=adaptive_vs_cached,
        prefix_medians_four_pde=prefix_medians_four_pde,
        heuristic_counts_round1=dict(Counter(m["comparison"] for m in misclass if m["round"] == 1)),
    )

    for name, table in (
        ("route_rounds", aggregate),
        ("medians", medians),
        ("round_totals", round_totals),
        ("prefix_costs", prefixes),
        ("heuristic_check", misclass),
    ):
        full_assess.freeze_output(out / f"{name}.csv", full_assess.csv_bytes(table), create)
    full_assess.freeze_output(
        out / "receipt_hashes.json",
        (json.dumps(sources, sort_keys=True, indent=2) + "\n").encode("utf8"),
        create,
    )
    full_assess.freeze_output(
        out / "summary.json",
        (json.dumps(summary, indent=2) + "\n").encode("utf8"),
        create,
    )
    return summary


def write_status(out, total, done_count, last_line, cum_scale, recent_scale, eta_dt, finished=False):
    payload = dict(
        updated_at=datetime.now().isoformat(timespec="seconds"),
        completed=done_count,
        total=total,
        cumulative_scale_vs_nominal=round(cum_scale, 4),
        recent_scale_vs_nominal=round(recent_scale, 4),
        estimated_completion=eta_dt.isoformat(timespec="seconds") if eta_dt else None,
        finished=finished,
        last_unit=last_line,
    )
    trial.store(out / "status.json", payload)


def log_line(out, text):
    print(text, flush=True)
    with (out / "progress.log").open("a", encoding="utf8") as fh:
        fh.write(text + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-check", "run", "verify", "worker"))
    parser.add_argument("--pool", type=Path, default=V2 / "full_run" / "AB")
    parser.add_argument("--orig", type=Path, default=V2 / "full_run" / "assessment")
    parser.add_argument("--route-audit", type=Path, default=V2 / "src" / "anc" / "route-audit" / "results")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--unit", nargs=3, metavar=("ROUND", "PROBLEM", "ROUTE"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.action == "worker":
        need(args.unit is not None, "Missing --unit")
        rnd, p, r = int(args.unit[0]), args.unit[1], args.unit[2]
        lock = load(out / "lock.json")
        need([rnd, p, r] in lock["schedule"], f"Unregistered worker unit: {rnd} {p} {r}")
        result = run_worker(r, args.pool.resolve(), p, lock)
        result.update(route=r, problem=p, round=rnd, protocol_sha256=digest(out / "lock.json"))
        trial.store(out / "receipts" / f"r{rnd}_{p}_{r}.json", result)
        return

    sched_info = pin_performance_cores()
    lock = make_lock(args.pool.resolve(), args.orig.resolve(), args.rounds, sched_info)
    if args.action == "self-check":
        for p in lock["groups"]:
            for r in ROUTES:
                rp = reference_receipt_path(args.orig.resolve(), args.route_audit.resolve(), p, r)
                need(rp.is_file(), f"Missing archived receipt: {rp}")
        hw = environment("Unified P-core pinned serial cold timing check",
                         precision="70 fractional bits; exact rational interval endpoints")
        nom_total = sum(NOMINAL_SECONDS[p, r] for _, p, r in lock["schedule"])
        print(json.dumps(dict(
            ok=True,
            units=len(lock["schedule"]),
            routes=list(ROUTES),
            nominal_total_seconds=round(nom_total, 1),
            nominal_total_minutes=round(nom_total / 60.0, 1),
            cpu=hw["cpu"]["model"],
            python=hw["python"],
            scheduling=sched_info,
            power=power_snapshot(),
            now=datetime.now().isoformat(timespec="seconds"),
        ), indent=2), flush=True)
        return

    lock_path = out / "lock.json"
    if lock_path.is_file():
        need(load(lock_path) == lock, "Protocol, inputs or route code changed; choose a fresh output directory")
    else:
        need(args.action == "run", f"Missing {lock_path}")
        trial.store(lock_path, lock)

    if args.action == "run":
        current = environment("Unified 6-route + Gauss serial cold study (P-core pinned)",
                              precision="70 fractional bits; exact rational interval endpoints")
        current["scheduling"] = sched_info
        hw_path = out / "hardware.json"
        if hw_path.exists():
            need(full_assess.cpu_key(load(hw_path)) == full_assess.cpu_key(current),
                 "Execution environment changed")
        else:
            trial.store(hw_path, current)

        total = len(lock["schedule"])
        done_items = []
        done_set = set()
        session_start = perf_counter()
        cflags = ABOVE_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
        log_line(
            out,
            f"=== START {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | total_units={total} | "
            f"affinity={sched_info.get('affinity_mask')} pri={sched_info.get('priority_class')} "
            f"no_eco_proc={sched_info.get('process_power_throttling_disabled')} "
            f"no_eco_thr={sched_info.get('thread_power_throttling_disabled')} ===",
        )
        for idx, (rnd, p, r) in enumerate(lock["schedule"], start=1):
            receipt = out / "receipts" / f"r{rnd}_{p}_{r}.json"
            tag = "cached" if receipt.exists() else "ran"
            if not receipt.exists():
                cmd = [
                    sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                    "--pool", str(args.pool.resolve()),
                    "--orig", str(args.orig.resolve()),
                    "--route-audit", str(args.route_audit.resolve()),
                    "--out", str(out),
                    "--unit", str(rnd), p, r,
                ]
                subprocess.run(cmd, check=True, creationflags=cflags)
            d = audit_unit(out, lock, args.orig.resolve(), args.route_audit.resolve(), rnd, p, r)
            sec = d["total_seconds"]
            done_items.append((rnd, p, r, sec))
            done_set.add((rnd, p, r))

            strict_done = [(pp, rr, s) for _, pp, rr, s in done_items if rr != "gauss"]
            cum_nom = sum(NOMINAL_SECONDS[pp, rr] for pp, rr, _ in strict_done)
            cum_act = sum(s for _, _, s in strict_done)
            cum_scale = (cum_act / cum_nom) if cum_nom >= 20.0 else 1.0
            recent = strict_done[-7:]
            rec_nom = sum(NOMINAL_SECONDS[pp, rr] for pp, rr, _ in recent)
            rec_act = sum(s for _, _, s in recent)
            rec_scale = (rec_act / rec_nom) if rec_nom >= 20.0 else cum_scale
            rem_nom = sum(NOMINAL_SECONDS[pp, rr] for rn, pp, rr in lock["schedule"] if (rn, pp, rr) not in done_set)
            rem_sec = rem_nom * rec_scale
            eta_dt = datetime.now() + timedelta(seconds=rem_sec)
            nodes = sum(row["nodes"] for row in d["rows"])
            sc = d["scheduling"]
            util = sc.get("cpu_utilization") or 0.0
            line = (
                f"[{idx:02d}/{total} {datetime.now().strftime('%H:%M:%S')}] "
                f"r{rnd} {p} {r:16s} {sec:7.2f}s ({tag}, nodes={nodes:,}, "
                f"cpu={sc['cpu_start']}->{sc['cpu_end']}, util={util:.2f}, ac={sc['ac_line_end']}) | "
                f"scale={rec_scale:.3f} (avg={cum_scale:.3f}) | rem={rem_sec/60:5.1f}m | ETA={eta_dt.strftime('%H:%M:%S')}"
            )
            log_line(out, line)
            write_status(out, total, len(done_items), line, cum_scale, rec_scale, eta_dt, finished=False)

        summary = summarize(out, lock, args.orig.resolve(), args.route_audit.resolve(), create=True)
        elapsed_min = (perf_counter() - session_start) / 60.0
        done_msg = f"=== DONE {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | session={elapsed_min:.1f}m | ALL {total} UNITS VERIFIED ==="
        log_line(out, done_msg)
        write_status(out, total, len(done_items), done_msg, 1.0, 1.0, datetime.now(), finished=True)
        for r in ROUTES:
            rt = summary["route_totals"][r]
            rs = ", ".join(f"{x:.2f}" for x in rt["round_seconds"])
            log_line(out, f"  SUMMARY {r:16s}: median={rt['median_seconds']:7.2f}s  rounds=[{rs}]  nodes={rt['nodes']:,}")
    else:
        summary = summarize(out, lock, args.orig.resolve(), args.route_audit.resolve(), create=False)
        print("Verified all receipts, P-core pinning, archive matches, cold/shared control equivalence, strict intersections, and CSV/JSON outputs.", flush=True)
        for r in ROUTES:
            rt = summary["route_totals"][r]
            print(f"  {r:16s}: median={rt['median_seconds']:7.2f}s  nodes={rt['nodes']:,}", flush=True)


if __name__ == "__main__":
    main()
