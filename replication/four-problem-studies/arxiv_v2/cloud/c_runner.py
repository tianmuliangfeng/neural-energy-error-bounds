"""Single-worker, CPU-only Colab execution of the registered C study on a mounted Drive."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

BASE = Path(__file__).resolve().parent.parent
SCALING = BASE / "experiments/scaling"
RUN = BASE / "run"
sys.path[:0] = [str(SCALING), str(BASE)]
from full_certify import RULE, describe, protocol_key, recheck, summarize, write_atomic
from full_report import check_receipt
from hardware import environment


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cpu_signature(h):
    fields = ("model", "physical_cores", "logical_cpus", "available_logical_cpus", "cgroup_cpu_max", "cgroup_memory_max")
    return dict(os=h["os"], machine_arch=h["machine_arch"], python=h["python"],
                python_implementation=h["python_implementation"], cpu={k:h["cpu"].get(k) for k in fields},
                numpy=h["packages"].get("numpy"), thread_environment=h["thread_environment"])


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes()==data, f"Existing Drive artifact differs: {path.name}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError as exc:
                import errno
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
                    raise
                os.sync()
        finally:
            f.close()
    try:
        tmp.replace(path)
        require(path.read_bytes()==data, f"Drive file readback differs: {path.name}")
    finally:
        tmp.unlink(missing_ok=True)


def checkpoint(path, binding, key, data=None, session=None):
    if not path.exists():
        if data is None:
            return None
        msg=dict(binding=binding, key=key, session=session, sha256=digest(data),
                 data=base64.b64encode(data).decode("ascii"))
        publish(path,(json.dumps(msg,sort_keys=True)+"\n").encode())
    obj=read(path)
    content=base64.b64decode(obj["data"],validate=True)
    require((obj["binding"], obj["key"], obj["sha256"])==(binding,key,digest(content))
            and (data is None or data==content), "Incomplete or conflicting Drive object: "+key)
    return content, obj["session"]


def worker(weight, method, tmp):
    # Match full_certify.py's parent timer and exact registered worker entry point.
    result=tmp/"result.json"
    start=perf_counter()
    subprocess.run([sys.executable,"-B",str(SCALING/"full_certify.py"),"--worker",method,
                    "--weight",str(weight),"--receipts",str(result),"--seconds",str(RULE["per_method_seconds"]),
                    "--cells",str(RULE["per_method_cells"])],check=True)
    elapsed=perf_counter()-start
    record=read(result)
    record["process_elapsed_seconds"]=elapsed
    write_atomic(result,record)
    return result.read_bytes()


def run_study(drive, bundle_sha):
    from baseline import activate
    manifest=read(BASE/"input-manifest.json")
    for rel,expected in manifest["files"].items():
        require(digest((BASE/rel).read_bytes())==expected,"Frozen input changed: "+rel)
    roster=manifest["jobs"]
    pkey=protocol_key()
    require(len(roster)==228 and read(RUN/"assessment-inputs.json")=={"C":roster}
            and pkey==manifest["protocol_key"],"Wrong registered roster or certification program")
    hw=environment("Colab C serial CPU certification", "cpu", precision="70 fractional bits")
    signature=cpu_signature(hw)
    machine=digest(json.dumps(signature,sort_keys=True).encode())
    session=digest(Path("/proc/sys/kernel/random/boot_id").read_bytes())[:16]
    binding={"input_zip_sha256":bundle_sha,"protocol_key":pkey,"cpu_fingerprint":machine}
    out=drive/("C-certification-"+bundle_sha[:12]+"-"+machine[:12])
    publish(out/"binding.json",(json.dumps(binding,sort_keys=True)+"\n").encode())
    print("Drive result directory:",out,"| CPU:",signature["cpu"]["model"],"| session:",session,flush=True)
    print("Starting or resuming in this CPU environment.",flush=True)
    sessions={}
    receipts=RUN/"scaling"
    paths={k:RUN/"C"/k/(k+".json") for k in sorted(roster)}
    # Keep the first formal trial small; each method always starts in a fresh process.
    first="P1_physical_d2_m4_seed0_p0"
    ordered=[first,*[k for k in paths if k!=first]]
    for i,job in enumerate(ordered):
        weight=paths[job]
        _,field=describe(weight)
        require(field["sha256"]==roster[job],"Unregistered weight "+job)
        for method in RULE["methods"]:
            rel=f"scaling/{job}/{method}.json"
            saved=out/"checkpoints"/(job+"-"+method+".json")
            obj=checkpoint(saved,binding,rel)
            if obj is None:
                with TemporaryDirectory(dir=BASE) as temp:
                    data=worker(weight,method,Path(temp))
                checked=json.loads(data)
                check_receipt(checked,method,field,pkey)
                require(cpu_signature(checked["hardware"])==signature,"Worker CPU signature changed")
                obj=checkpoint(saved,binding,rel,data,session)
            data,origin=obj
            record=json.loads(data)
            check_receipt(record,method,field,pkey)
            require(cpu_signature(record["hardware"])==signature,"Imported record from a different CPU environment")
            publish(RUN/rel,data)
            sessions[rel]=origin
            if i==0:
                print("Formal first-weight result persisted and read back:",rel,"SHA-256",digest(data),
                      "worker seconds",record["process_elapsed_seconds"],flush=True)
        print(f"Confirmed {i+1}/228 weights, {len(sessions)}/456 timed CPU receipts", flush=True)
    write_atomic(receipts/"summary.json",summarize(paths,receipts))
    # Run the original fixed-mesh recheck for each receipt. Verified hashes are resumable.
    activate()
    seal={}
    for i,job in enumerate(paths):
        for method in RULE["methods"]:
            rel=f"{job}/{method}.json"
            record=receipts/rel
            fingerprint=digest(record.read_bytes())
            saved=out/"replay"/(job+"-"+method+".json")
            old=checkpoint(saved,binding,rel)
            if old is None:
                recheck(paths[job],read(record))
                old=checkpoint(saved,binding,rel,fingerprint.encode("ascii"),session)
            require(old[0]==fingerprint.encode("ascii"),"Stale fixed-mesh replay: "+rel)
            seal[rel]=fingerprint
        if i%10==0: print(f"Replayed {i+1}/228 weights",flush=True)
    require(len(seal)==456,"Incomplete fixed-mesh audit")
    (receipts/"verified-receipt-hashes.json").write_text(json.dumps(seal,sort_keys=True,indent=2)+"\n", encoding="utf-8")
    # Per-weight diagnostics are immutable once written; the report's --check recomputes them.
    analysis=out/"scaling-analysis"
    report=[sys.executable,"-B",str(SCALING/"full_report.py"),"--weights",str(RUN/"C"),
            "--receipts",str(receipts),"--output",str(analysis)]
    for flags in ([],["--check"]):
        subprocess.run(report+flags,check=True)
    files={"scaling/"+k:receipts/k for k in seal}
    for n in ("verified-receipt-hashes.json","summary.json"):
        files["scaling/"+n]=receipts/n
    for job in paths:
        key="per_weight/"+job+".json"
        files["scaling-analysis/"+key]=analysis/key
    files["scaling-analysis/full_report.json"]=analysis/"full_report.json"
    info=dict(schema="colab-c-certification/1", provider="Google Colab", **binding,
              cpu_signature=signature,hardware=hw,session_by_receipt=sessions,
              verified_receipts=456,verified_weights=228,checks=["fixed_mesh_replay","full_report","full_report_check"],
              files={k:digest(v.read_bytes()) for k,v in files.items()})
    final=out/"c-certification-results.zip"
    if not final.exists():
        with TemporaryDirectory(dir=BASE) as tmp:
            local=Path(tmp)/"results.zip"
            with ZipFile(local,"w",ZIP_DEFLATED) as z:
                for key,p in sorted(files.items()): z.write(p,key)
                z.writestr("colab-c-run.json",json.dumps(info,sort_keys=True,indent=2)+"\n")
            publish(final,local.read_bytes())
    with ZipFile(final) as z:
        require(sorted(z.namelist())==sorted([*files,"colab-c-run.json"]), "Invalid final file roster")
        old=json.loads(z.read("colab-c-run.json"))
        require(all(old[k]==info[k] for k in info if k!="hardware")
                and cpu_signature(old["hardware"])==signature and all(digest(z.read(k))==v for k,v in info["files"].items()),
                "Final archive readback mismatch")
    checksum=digest(final.read_bytes())
    publish(out/"c-certification-results.zip.sha256",(checksum+"  "+final.name+"\n").encode())
    print("Complete. Final verified transport:",final,"SHA-256",checksum,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive",type=Path,required=True)
    p.add_argument("--input-sha256",required=True)
    a=p.parse_args()
    import fcntl
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU-only bootstrap required")
    with (BASE/".active.lock").open("a") as local_lock:
        fcntl.flock(local_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_study(a.drive,a.input_sha256)
