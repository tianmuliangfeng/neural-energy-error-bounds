"""Link the exact same trained weights to CPU assessment and ranking records."""
import argparse
from pathlib import Path
import json
import os
import sys

HERE=Path(__file__).resolve().parent
V2=HERE.parents[1]
sys.path[:0]=[str(V2),str(HERE.parent/"ranking")]
from hardware import environment
from pool import digest, inputs, load, need


def signature(hw):
    proc=hw["cpu"]
    return dict(device=hw["device_used"],os=hw["os"],cpu_model=proc["model"],architecture=hw["machine_arch"],
        logical=proc["logical_cpus"],available=proc["available_logical_cpus"],physical=proc["physical_cores"],
        python=hw["python"],implementation=hw["python_implementation"],thread_env=hw["thread_environment"])


def build(folder,a,b):
    candidates,_=inputs(folder)
    training_lock=load(folder/"registration/lock.json")
    A,B=load(a/"lock.json"),load(b/"lock.json")
    a_hw=load(a/"hardware.json"); b_hw=B["hardware"]
    need(a_hw["device_used"]==b_hw["device_used"]=="cpu","These two verifiers must run on CPU")
    manifest={k:digest(folder/k) for k in ("pool.json","candidates.json","registration/lock.json")}
    need(A["input_hashes"]==B["inputs"]["pool_manifests"]==manifest,"Different training manifests")
    a_seal=load(a/"receipt_hashes.json")
    b_seal=load(b/"results.json")["receipts"]
    for name,checksum in a_seal.items():
        need(digest(a/"receipts"/name)==checksum,"A receipt failed its stored digest")
        d=load(a/"receipts"/name)
        need(d["protocol_sha256"]==digest(a/"lock.json"),name)
        for r in d["rows"]:
            need(r["weights_sha256"]==candidates[r["candidate"]]["sha256"],r["candidate"])
    for stage in ("strict","diagnostic"):
        for key,checksum in b_seal[stage].items():
            path=b/stage/(key+".json")
            need(digest(path)==checksum and load(path)["sha256"]==candidates[key]["sha256"],key)
    used={k for ids in A["groups"].values() for k in ids}
    need(used<=set(b_seal["strict"]),"A and B do not cover common IDs")
    jobs={}; actual={}
    for key in sorted(used):
        c=candidates[key]; job_id=c["job"]
        if job_id not in jobs:
            path=folder/"jobs"/job_id/"receipt.json"
            rec=load(path); hw=rec["training"]["hardware"]
            need(rec["job_id"]==job_id and rec["lock_sha256"]==manifest["registration/lock.json"],job_id)
            dev=hw["device_used"].split(":")[0]
            need(dev==training_lock["runtime"]["device"].split(":")[0] and dev in ("cpu","cuda"),job_id)
            gpu=hw.get("torch_runtime",{}).get("selected_gpu")
            if dev=="cuda":
                need(bool(gpu) and bool(hw["torch_runtime"]["cuda_build"]),"CUDA execution lacks device identity")
            jobs[job_id]=dict(receipt_sha256=digest(path),training_hardware=signature(hw),
                gpu_used=gpu if dev=="cuda" else None,torch_runtime=hw["torch_runtime"],
                training_seconds=rec["training"]["training_seconds"])
            actual[job_id]={m["id"]:m["sha256"] for m in rec["candidates"]}
        need(c["sha256"]==actual[job_id][key] and A["weights"][key]==c["sha256"],key)
    return dict(training_manifest_hashes=manifest,common_weight_count=len(used),
        distinct_common_weight_hashes=len({candidates[key]["sha256"] for key in used}),
        A_hardware_sha256=digest(a/"hardware.json"),A_protocol_sha256=digest(a/"lock.json"),
        A_complete_receipts_sha256=digest(a/"receipt_hashes.json"),
        B_hardware_and_protocol_sha256=digest(b/"lock.json"),B_results_sha256=digest(b/"results.json"),
        A_execution=signature(a_hw),B_execution=signature(b_hw),B_workers=B["workers"],
        same_recorded_cpu_configuration=signature(a_hw)==signature(b_hw),
        same_recorded_cpu_configuration_and_both_serial=signature(a_hw)==signature(b_hw) and B["workers"]==1,
        training_jobs=jobs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",type=Path); p.add_argument("--assessment",type=Path)
    p.add_argument("--ranking",type=Path,required=True); p.add_argument("--output",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--before-resume",action="store_true",help="Check current CPU signature against an interrupted B run")
    a=p.parse_args()
    if a.before_resume:
        previous=load(a.ranking/"lock.json")["hardware"]
        current=environment("check before resumed CPU assessment/ranking",device="cpu")
        need(signature(previous)==signature(current),"CPU environment differs; collect a separate batch")
        print("Current CPU, operating system, Python, availability and threading match the B registration.")
        return
    if a.pool is None or a.assessment is None or a.output is None:
        p.error("Supply --pool, --assessment and --output or use --before-resume.")
    result=build(a.pool,a.assessment,a.ranking)
    if a.output.exists():
        need(load(a.output)==result,"Hardware or measured inputs changed")
    elif a.write:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_bytes((json.dumps(result,indent=2,sort_keys=True)+"\n").encode())
    else:
        raise FileNotFoundError(a.output)
    print(result["common_weight_count"],"same hashed weights on all routes; same CPU configuration and both serial:",
          result["same_recorded_cpu_configuration_and_both_serial"])
    # The original, already-running controller cannot reload its Python source.
    # Let it exit naturally after its final A/B audit, before its legacy local C
    # stage. Only its registered PID and production output activate this handoff.
    run=V2/"full_run"
    mode=run/"cloud-C-mode.json"
    if a.write and a.output.resolve()==(run/"posthoc/machine_link.json").resolve() and mode.is_file():
        legacy=load(mode).get("legacy_controller_pid")
        if legacy==os.getppid():
            receipt=dict(legacy_controller_pid=legacy,verified_weights=result["common_weight_count"],
                         machine_link_sha256=digest(a.output),assessment_receipts_sha256=result["A_complete_receipts_sha256"],
                         ranking_results_sha256=result["B_results_sha256"])
            path=run/"local-AB-complete.json"
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
            tmp.replace(path)
            print("A/B audit passed. The registered successor owns the remaining cloud C and rendering stages.")
            raise SystemExit(75)


if __name__=="__main__":
    main()
