"""Generate, freeze and verify the four fixed predictor pools used by experiments A and B."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
SCALING = HERE.parent / "scaling"
sys.path.insert(0, str(SCALING))
import train as ritz


PROTOCOL = HERE / "protocol.json"
PLAN = json.loads(PROTOCOL.read_bytes())
PARAMS = ("W1", "b1", "W2", "b2", "w3", "b3")
SOURCES = (PROTOCOL, Path(__file__), SCALING / "train.py", SCALING / "protocol.json", V2 / "hardware.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lock_file(out):
    return out / "registration" / "lock.json"


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def list_jobs(mode):
    jobs = {}
    for problem in PLAN["problems"]:
        for coordinate in PLAN["coordinates"]:
            tasks = [("seed", seed, PLAN["seed_family"]["width"])
                     for seed in PLAN["seed_family"]["seeds"]]
            tasks += [("width", PLAN["width_family"]["seed"], width)
                      for width in PLAN["width_family"]["widths"]]
            for family, seed, width in tasks:
                tag = f"seed{seed}" if family == "seed" else f"width{width}"
                if mode == "pilot" and (problem, coordinate, tag) != tuple(
                        PLAN["pilot"][key] for key in ("problem", "coordinate", "job")):
                    continue
                jobs[f"{problem}_{coordinate}_{tag}"] = dict(problem=problem,
                    coordinate=coordinate, family=family, seed=seed, width=width, depth=2, penalty=0)
    return jobs


def names(job, mode):
    prefix = f'{job["problem"]}_{job["coordinate"]}_'
    step_list = PLAN[mode]["checkpoint_steps"]
    if job["family"] == "seed" and job["seed"] == 0:
        ids = [prefix + f"checkpoint{step}" for step in step_list]
        for sigma in PLAN["perturbations"]["sigma"]:
            for rep in PLAN["perturbations"]["replicates"]:
                ids.append(prefix + f"noise{sigma}_rep{rep}")
    else:
        ids = []
    tag = f'seed{job["seed"]}' if job["family"] == "seed" else f'width{job["width"]}'
    return ids + [prefix + tag]


def source_hashes():
    return {p.relative_to(V2).as_posix(): digest(p) for p in SOURCES}


def configure(device):
    if device == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import numpy as np
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but a CUDA-enabled PyTorch device is unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                device=device, cuda_build=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None)


def perturb(payload, sigma, rep, job):
    import numpy as np
    pi = list(PLAN["problems"]).index(job["problem"])
    ci = PLAN["coordinates"].index(job["coordinate"])
    seed = 17000 + 100*pi + 10*ci + rep
    rng = np.random.Generator(np.random.PCG64(seed))
    def transform(value):
        if isinstance(value, list):
            return [transform(child) for child in value]
        original = float(Fraction(value))
        perturbed = original + sigma * abs(original) * float(rng.standard_normal())
        return str(Fraction(perturbed))
    updated = {key: transform(payload["network"][key]) for key in PARAMS}
    return dict(payload, network=dict(payload["network"], **updated)), seed


def run_job(stage_dir, job_id, job, mode, device):
    start = perf_counter()
    wanted = set(names(job, mode))
    spec = PLAN[mode]
    prefix = f'{job["problem"]}_{job["coordinate"]}_'
    seed_zero = job["family"] == "seed" and job["seed"] == 0
    rows = []
    def add(candidate_id, family, payload, **fields):
        path = stage_dir / (candidate_id + ".json")
        if path.exists() or candidate_id not in wanted:
            raise ValueError(f"Duplicate or unexpected candidate {candidate_id}")
        ritz.store(path, payload)
        rows.append(dict(id=candidate_id, family=family, file=path.name, sha256=digest(path), **fields))
    def checkpoint(step, payload):
        add(prefix + f"checkpoint{step}", "checkpoint", payload, adam_step=step,
            trajectory=job_id, before_lbfgs=True)
    rec = ritz.train(job, spec, stage_dir, device, stage="A/B Deep Ritz training",
                     checkpoint_steps=spec["checkpoint_steps"] if seed_zero else (),
                     on_checkpoint=checkpoint if seed_zero else None)
    final = stage_dir / rec.pop("file")
    terminal = stage_dir / (job_id + ".json")
    final.rename(terminal)
    if rec.pop("sha256") != digest(terminal):
        raise ValueError("Training output changed during export")
    rows.append(dict(id=job_id, family=job["family"], file=terminal.name, sha256=digest(terminal),
                     trajectory=job_id, after_lbfgs=True))
    if seed_zero:
        payload = json.loads(terminal.read_bytes())
        for sigma in PLAN["perturbations"]["sigma"]:
            for rep in PLAN["perturbations"]["replicates"]:
                field, noise_seed = perturb(payload, sigma, rep, job)
                add(prefix + f"noise{sigma}_rep{rep}", "perturbation", field, sigma=sigma,
                    replicate=rep, noise_seed=noise_seed, parent=job_id, parent_sha256=digest(terminal))
    if {r["id"] for r in rows} != wanted:
        raise ValueError(f"Missing candidates for {job_id}")
    return dict(job_id=job_id, job=job, mode=mode, candidates=rows, training=rec,
                elapsed_seconds_including_export=perf_counter()-start)


def validate_weight(path, job):
    field = json.loads(path.read_bytes())
    problem = [field[k] for k in ("interface", "kappa", "load")]
    if problem != PLAN["problems"][job["problem"]] or field["coordinate"] != job["coordinate"]:
        raise ValueError(f"Incorrect PDE or coordinate at {path}")
    net, w = field["network"], job["width"]
    if net["architecture"] != "dense_tanh2" or set(net) != set(PARAMS) | {"architecture"}:
        raise ValueError(f"Incorrect network schema at {path}")
    def check(array, shape):
        if shape:
            if not isinstance(array, list) or len(array) != shape[0]:
                raise ValueError(f"Incorrect weight shape at {path}")
            for entry in array:
                check(entry, shape[1:])
        else:
            q = Fraction(array)
            if str(q) != array or Fraction(float(q)) != q:
                raise ValueError(f"Weight is not a canonical exact binary64 rational at {path}")
    for k, shape in zip(PARAMS, ((w,2),(w,),(w,w),(w,),(w,),())):
        check(net[k], shape)
    return field


def verify_job(folder, job_id, job, lock, require_numpy=False):
    rec = json.loads((folder / "receipt.json").read_bytes())
    mode = lock["mode"]
    if (rec["job_id"], rec["job"], rec["mode"], rec["lock_sha256"]) != (
            job_id, job, mode, digest(lock_file(folder.parents[1]))):
        raise ValueError(f"Wrong metadata at {folder}")
    rows = rec["candidates"]
    if sorted(r["id"] for r in rows) != sorted(names(job, mode)):
        raise ValueError(f"Incomplete or duplicate candidates at {folder}")
    terminal = folder / (job_id + ".json")
    for row in rows:
        path = folder / (row["id"] + ".json")
        if row["file"] != path.name or digest(path) != row["sha256"]:
            raise ValueError(f"File or hash mismatch for {row['id']}")
        payload = validate_weight(path, job)
        if row["family"] == "checkpoint":
            if row["adam_step"] not in PLAN[mode]["checkpoint_steps"] or row["trajectory"] != job_id:
                raise ValueError(f"Unexpected checkpoint metadata at {path}")
        elif row["family"] == "perturbation":
            if row["parent_sha256"] != digest(terminal) or row["parent"] != job_id:
                raise ValueError(f"Wrong perturbation parent at {path}")
            if require_numpy:
                ref, noise_seed = perturb(json.loads(terminal.read_bytes()), row["sigma"], row["replicate"], job)
                if ref != payload or noise_seed != row["noise_seed"]:
                    raise ValueError(f"Perturbation replay mismatch at {path}")
        elif row["family"] != job["family"] or row["id"] != job_id:
            raise ValueError(f"Wrong terminal job metadata at {path}")
    hardware = rec["training"]["hardware"]
    if hardware["device_used"] != lock["runtime"]["device"] or hardware["seed"] != job["seed"]:
        raise ValueError(f"Hardware or training seed mismatch at {folder}")
    if not all(math.isfinite(rec["training"][k]) for k in ("initial_F","final_F","training_seconds")):
        raise ValueError(f"Invalid training quantities at {folder}")
    return rec


def install_lock(out, protocol):
    out.mkdir(parents=True, exist_ok=True)
    path = lock_file(out)
    if not path.exists():
        with TemporaryDirectory(dir=out) as tmp:
            registration = Path(tmp) / "registration"
            registration.mkdir()
            write_json(registration / "lock.json", protocol)
            try:
                registration.rename(path.parent)
            except OSError:
                if not path.is_file():
                    raise
    if json.loads(path.read_bytes()) != protocol:
        raise ValueError("Existing run used another protocol, source, device or runtime")
    return path


def execute(args):
    jobs = list_jobs(args.mode)
    selected = list(jobs) if args.all or args.mode == "pilot" and not args.jobs else args.jobs
    if not selected or len(set(selected)) != len(selected) or set(selected)-set(jobs):
        raise ValueError("Select distinct IDs from list, or pass --all for a full batch")
    if args.mode == "pilot" and args.device != "cpu":
        raise ValueError("The archived pilot protocol specifies CPU training")
    if PLAN["problems"] != ritz.CONFIG["problems"]:
        raise ValueError("Pool and training protocol PDEs disagree")
    runtime = configure(args.device)
    lock = dict(schema=1, mode=args.mode, runtime=runtime, sources=source_hashes(),
                candidate_plan=PLAN, planned_jobs=list(jobs))
    lock_path = install_lock(args.out, lock)
    jobs_dir = args.out / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    for job_id in selected:
        target = jobs_dir / job_id
        if not target.is_dir():
            with TemporaryDirectory(dir=jobs_dir, prefix=".staging-") as tmp:
                batch = Path(tmp) / job_id
                batch.mkdir()
                rec = run_job(batch, job_id, jobs[job_id], args.mode, args.device)
                rec["lock_sha256"] = digest(lock_path)
                write_json(batch / "receipt.json", rec)
                try:
                    batch.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
        rec = verify_job(target, job_id, jobs[job_id], lock)
        print(job_id, len(rec["candidates"]), "frozen candidates", flush=True)


def collect(out, verify_noise=False):
    lock = json.loads(lock_file(out).read_bytes())
    jobs = list_jobs(lock["mode"])
    if lock["candidate_plan"] != PLAN or lock["sources"] != source_hashes() or lock["planned_jobs"] != list(jobs):
        raise ValueError("The current source or candidate plan differs from the frozen run")
    by_problem, index = {}, {}
    for job_id, job in jobs.items():
        folder = out / "jobs" / job_id
        if not (folder / "receipt.json").is_file():
            raise ValueError(f"Missing planned job {job_id}; finish training before assessment")
        rec = verify_job(folder, job_id, job, lock, verify_noise)
        group = by_problem.setdefault(job["problem"], [])
        for row in rec["candidates"]:
            if row["id"] in index:
                raise ValueError("Repeated candidate ID")
            path = (folder / row["file"]).relative_to(out).as_posix()
            index[row["id"]] = dict(row, path=path, job=job_id, coordinate=job["coordinate"],
                                    width=job["width"], seed=job["seed"], problem=job["problem"])
            group.append(row["id"])
    pool = {}
    for key, ids in by_problem.items():
        if lock["mode"] == "full":
            counts = Counter(index[i]["family"] for i in ids)
            if counts != {"seed":16,"checkpoint":16,"width":8,"perturbation":8}:
                raise ValueError(f"Wrong candidate composition for {key}: {counts}")
        ids.sort(key=lambda s: sha256(s.encode()).digest())
        pool[key] = [index[i]["path"] for i in ids]
    return pool, dict(mode=lock["mode"], lock_sha256=digest(lock_file(out)),
                      candidates=index, distinct_weight_files_by_sha256=len({r["sha256"] for r in index.values()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for cmd in ("list", "train", "assemble", "verify"):
        p = subs.add_parser(cmd)
        if cmd in ("list", "train"):
            p.add_argument("--mode", required=True, choices=("full","pilot"))
        if cmd != "list":
            p.add_argument("--out", type=Path, required=True)
        if cmd == "train":
            p.add_argument("--device", choices=("cpu","cuda"), required=True)
            group = p.add_mutually_exclusive_group()
            group.add_argument("--jobs", nargs="+")
            group.add_argument("--all", action="store_true")
        if cmd == "verify":
            p.add_argument("--replay-noise", action="store_true", help="Recompute Gaussian perturbations using NumPy")
    args = parser.parse_args()
    if args.action == "list":
        print("\n".join(list_jobs(args.mode)))
    elif args.action == "train":
        execute(args)
    else:
        pool, index = collect(args.out, getattr(args, "replay_noise", False))
        for name, obj in (("pool.json", pool), ("candidates.json", index)):
            path = args.out / name
            if path.is_file():
                if json.loads(path.read_bytes()) != obj:
                    raise ValueError(f"Manifest mismatch at {path}")
            elif args.action == "assemble":
                write_json(path, obj)
            else:
                raise FileNotFoundError(path)
        print(len(index["candidates"]), "frozen candidates across", len(pool), "PDE(s)")


if __name__ == "__main__":
    main()
