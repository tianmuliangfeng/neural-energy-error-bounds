"""Train only the locked GPU-selected subset; each visible GPU gets independent jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED


def worker(ids, output, device):
    import torch
    from train import CONFIG, PROTOCOL, configurations, name, train, store
    from hashlib import sha256
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs={name(j):j for j in configurations(True)}
    for key in ids:
        folder=output/key
        folder.mkdir()
        receipt=train(jobs[key],CONFIG["full_proposed"],folder,device)
        store(folder/"manifest.json",dict(mode="full_proposed",protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
              records=[receipt], device=device))
        print(key, receipt["training_seconds"],flush=True)


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    base=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(base/"experiments/scaling"))
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        worker(json.loads(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
        return
    import torch
    ids=json.loads((base/"cloud/plan.json").read_bytes())["gpu_C"]
    slots=min(2,torch.cuda.device_count())
    if not slots:
        raise RuntimeError("This run requires a GPU")
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        procs=[subprocess.Popen([sys.executable,"-B",str(Path(__file__)), "worker",
                                 json.dumps(ids[i::slots]), str(folder),f"cuda:{i}"])
               for i in range(slots)]
        statuses=[p.wait() for p in procs]
        with ZipFile("/kaggle/working/gpu-results.zip","w",ZIP_DEFLATED) as out:
            for path in sorted(folder.rglob("*.json")):
                out.write(path,path.relative_to(folder).as_posix())
        print("GPU slot exit codes",statuses,flush=True)
        if any(statuses):
            raise RuntimeError("One or more shards failed")


if __name__=="__main__":
    main()
