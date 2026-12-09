"""Train and freeze the scaling pilot, or a selected entry of the proposed full grid."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
CONFIG = json.loads(PROTOCOL.read_text(encoding="utf-8"))
sys.path.insert(0, str(HERE.parents[1]))
from hardware import environment


def configurations(full):
    spec = CONFIG["full_proposed" if full else "pilot"]
    variants = [(2, width, coord, 0) for width, coord in product(
        spec["two_layer_widths" if full else "widths"], spec["coordinates"])]
    if full:
        variants += [(2, width, "resistance", spec["additional_resistance_penalty"])
                     for width in spec["two_layer_widths"]]
        variants += [(depth, width, "resistance", 0) for depth, width in product(
            spec["additional_unregularized_resistance_depths"], spec["additional_deep_widths"])]
    return [dict(problem=problem, seed=seed, depth=depth, width=width,
                 coordinate=coord, penalty=penalty)
            for problem, seed in product(spec["problems"], spec["seeds"])
            for depth, width, coord, penalty in variants]


def name(job):
    return "{problem}_{coordinate}_d{depth}_m{width}_seed{seed}_p{penalty}".format(**job)


def store(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write("\n")


def nodes(problem, coordinate, degree):
    import numpy as np
    alpha_str, kappa_str, load = CONFIG["problems"][problem]
    alpha, kappa = float(Fraction(alpha_str)), float(Fraction(kappa_str))
    R = alpha+(1-alpha)/kappa
    z, w = np.polynomial.legendre.leggauss(degree)
    unit, unit_w = (z+1)/2, w/2
    point_rows, weight_rows, material_rows, slope_rows, load_rows = [], [], [], [], []
    for lo, hi, a in ((0., alpha, 1.), (alpha, 1., kappa)):
        x, y = np.meshgrid(lo+(hi-lo)*unit, unit, indexing="ij")
        t = x if coordinate == "physical" else lo/R+(x-lo)/(a*R)
        point_rows.append(np.column_stack((t.ravel(), y.ravel())))
        weight_rows.append(((hi-lo)*np.outer(unit_w, unit_w)).ravel())
        material_rows.append(np.full(x.size, a))
        slope_rows.append(np.full(x.size, 1. if coordinate == "physical" else 1/(a*R)))
        load_rows.append((1/(1+x+y) if load == "reciprocal" else np.ones_like(x)).ravel())
    return tuple(map(np.concatenate, (point_rows, weight_rows, material_rows, slope_rows, load_rows)))


def frozen_payload(job, layers):
    """Serialize the continuous predictor with the exact rationals of its binary64 weights."""
    matrices = [layer.weight.detach().cpu().numpy() for layer in layers]
    biases = [layer.bias.detach().cpu().numpy() for layer in layers]
    def exact(arr):
        if arr.ndim == 0:
            return str(Fraction(float(arr)))
        return [exact(v) for v in arr]
    if job["depth"] == 2:
        net = dict(architecture="dense_tanh2", W1=exact(matrices[0]), b1=exact(biases[0]),
                   W2=exact(matrices[1]), b2=exact(biases[1]), w3=exact(matrices[-1][0]),
                   b3=exact(biases[-1][0]))
    else:
        net = dict(architecture="dense_tanh_layers", hidden=[
            dict(weight=exact(w), bias=exact(b)) for w, b in zip(matrices[:-1], biases[:-1])],
            output_weight=exact(matrices[-1][0]), output_bias=exact(biases[-1][0]))
    alpha, kappa, load = CONFIG["problems"][job["problem"]]
    return dict(interface=alpha, kappa=kappa, load=load, coordinate=job["coordinate"], network=net)


def train(job, spec, output, device, *, checkpoint_steps=(), on_checkpoint=None,
          stage="C Deep Ritz training", timing_steps=()):
    import numpy as np
    import torch
    from torch import nn
    steps = set(checkpoint_steps)
    if (any(type(k) is not int or not 1 <= k <= spec["adam_steps"] for k in steps)
            or bool(steps) != (on_checkpoint is not None)):
        raise ValueError("Provide a callback with nonempty integer Adam checkpoint steps in range.")
    timing_steps = set(timing_steps)
    if any(type(k) is not int or not 1 <= k <= spec["adam_steps"] for k in timing_steps):
        raise ValueError("Adam timing step outside the run")
    torch.manual_seed(job["seed"])
    torch.set_default_dtype(torch.float64)
    hardware = environment(stage, device, torch_module=torch,
                           precision="float64", seed=job["seed"])
    xy, weights, material, slope, force = (torch.from_numpy(a).to(device) for a in nodes(
        job["problem"], job["coordinate"], spec["gauss_order_per_axis_per_material"]))
    xy.requires_grad_()
    dimensions = [2]+[job["width"]]*job["depth"]+[1]
    layers = nn.ModuleList(nn.Linear(i, j) for i, j in zip(dimensions, dimensions[1:])).to(device)
    def objective():
        h = xy
        for layer in list(layers)[:-1]:
            h = torch.tanh(layer(h))
        t, y = xy.unbind(1)
        v = t*(1-t)*y*(1-y)*layers[-1](h).squeeze(1)
        grad, = torch.autograd.grad(v.sum(), xy, create_graph=True)
        density = material*((slope*grad[:, 0]).square()+grad[:, 1].square())-2*force*v
        energy = weights @ density
        return energy, energy+job["penalty"]*layers[0].weight.square().sum()
    def timestamp():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        return perf_counter()
    start = timestamp()
    initial = float(objective()[0].detach())
    opt = torch.optim.Adam(layers.parameters(), lr=spec["adam_initial_lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec["adam_steps"])
    stamps = {}
    for step in range(1, spec["adam_steps"]+1):
        opt.zero_grad(set_to_none=True)
        xy.grad = None
        objective()[1].backward()
        opt.step()
        schedule.step()
        if step in steps:
            on_checkpoint(step, frozen_payload(job, layers))
        if step in timing_steps:
            stamps[step] = timestamp()-start
    adam_seconds = timestamp()-start
    lb = torch.optim.LBFGS(layers.parameters(), max_iter=spec["lbfgs_max_iter"],
                           max_eval=2*spec["lbfgs_max_iter"], line_search_fn="strong_wolfe",
                           history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12)
    def closure():
        lb.zero_grad(set_to_none=True)
        xy.grad = None
        value = objective()[1]
        value.backward()
        return value
    lb.step(closure)
    elapsed = timestamp()-start
    raw, final = (float(x.detach()) for x in objective())
    matrices = [layer.weight.detach().cpu().numpy() for layer in layers]
    path = output / (name(job)+".json")
    store(path, frozen_payload(job, layers))
    result = dict(job=job, hardware=hardware, file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                parameters=sum(p.numel() for p in layers.parameters()), initial_F=initial,
                final_F=raw, final_penalized_objective=final, training_seconds=elapsed,
                adam_seconds=adam_seconds, lbfgs_evaluations=lb.state[next(iter(layers.parameters()))]["func_evals"],
                max_first_row_l2=float(np.linalg.norm(matrices[0], axis=1).max()),
                product_spectral_norms=float(np.prod([np.linalg.norm(w, 2) for w in matrices])))
    if timing_steps:
        result["adam_timestamps_seconds"] = stamps
    return result


def steep_control(base, output):
    item = dict(base)
    payload = json.loads((output/base["file"]).read_text(encoding="utf-8"))
    factor = CONFIG["pilot"]["steepness_control"]["factor"]
    net = payload["network"]
    net["W1"] = [[str(Fraction(x)*factor) for x in row] for row in net["W1"]]
    net["b1"] = [str(Fraction(x)*factor) for x in net["b1"]]
    path = output / ("steep_control_"+base["file"])
    store(path, payload)
    item.update(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                control_parent_sha256=base["sha256"], max_first_row_l2=factor*base["max_first_row_l2"],
                product_spectral_norms=factor*base["product_spectral_norms"])
    for key in ("initial_F","final_F","final_penalized_objective","training_seconds","adam_seconds","lbfgs_evaluations"):
        del item[key]
    item["hardware"] = environment("C constructed steepness control", "cpu", precision="exact rational")
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--full-job", help="One proposed full-grid job ID")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="Pilot uses CPU; full jobs may train on CUDA with separately recorded hardware.")
    p.add_argument("--list-full", action="store_true")
    args = p.parse_args()
    jobs = configurations(args.full_job is not None or args.list_full)
    if args.list_full:
        print("\n".join(map(name, jobs)))
        return
    if not args.output:
        p.error("--output must be a fresh directory")
    if args.device == "cuda" and not args.full_job:
        p.error("The pilot is locked to CPU.")
    if args.full_job:
        jobs = [j for j in jobs if name(j) == args.full_job]
        if len(jobs) != 1:
            p.error("unknown --full-job; use --list-full")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    mode = "full_proposed" if args.full_job else "pilot"
    spec = CONFIG[mode]
    records = [train(j, spec, args.output, args.device) for j in jobs]
    if not args.full_job:
        base = next(r for r in records if r["job"]["width"] == spec["steepness_control"]["width"])
        records.append(steep_control(base, args.output))
    store(args.output/"manifest.json", dict(mode=mode, protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
          system=platform.platform(), processor=platform.processor(), python=platform.python_version(),
          torch=torch.__version__, numpy=np.__version__, torch_threads=torch.get_num_threads(), records=records))
    for row in records:
        print(row["file"], row["parameters"], row["sha256"][:12], flush=True)


if __name__ == "__main__":
    main()
