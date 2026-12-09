"""Record the actual execution device and environment, without hostnames or account data."""
import argparse
import csv
import ctypes
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


def cpu_info():
    logical = os.cpu_count()
    result = dict(model=None, physical_cores=None, logical_cpus=logical,
                  available_logical_cpus=getattr(os, "process_cpu_count", os.cpu_count)(),
                  memory_bytes=None)
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            result["model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("remaining", ctypes.c_ulonglong * 6)]
        mem = Memory()
        mem.length = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            result["memory_bytes"] = mem.total
        size = ctypes.c_ulong()
        topology = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
        topology(0, None, ctypes.byref(size))
        if size.value:
            buf = ctypes.create_string_buffer(size.value)
            if topology(0, buf, ctypes.byref(size)):
                data = buf.raw
                pos = cores = 0
                while pos + 8 <= size.value:
                    step = int.from_bytes(data[pos + 4:pos + 8], "little")
                    if step < 8 or pos + step > size.value:
                        break
                    cores += 1
                    pos += step
                if pos == size.value:
                    result["physical_cores"] = cores
    elif Path("/proc/cpuinfo").is_file():
        records = [dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
                   for block in Path("/proc/cpuinfo").read_text().strip().split("\n\n")]
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in records]
        result["model"] = rows[0].get("model name") or platform.machine()
        cores = {(r["physical id"], r["core id"]) for r in rows if "physical id" in r and "core id" in r}
        result["physical_cores"] = len(cores) or None
        result["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if hasattr(os, "sched_getaffinity"):
            result["available_logical_cpus"] = len(os.sched_getaffinity(0))
        for attr, path in [("cgroup_cpu_max", "/sys/fs/cgroup/cpu.max"),
                           ("cgroup_memory_max", "/sys/fs/cgroup/memory.max")]:
            if Path(path).is_file():
                result[attr] = Path(path).read_text().strip()
    return result


def environment(stage, device="cpu", *, torch_module=None, precision=None, seed=None):
    record = dict(stage=stage, device_used=str(device), precision=precision, seed=seed,
                  utc=datetime.now(timezone.utc).isoformat(), os=platform.platform(),
                  machine_arch=platform.machine(), cpu=cpu_info(), python=platform.python_version(),
                  python_implementation=platform.python_implementation(), packages={},
                  gpu_inventory=[], gpu_probe="nvidia-smi unavailable", clock="time.perf_counter",
                  clock_resolution_seconds=time.get_clock_info("perf_counter").resolution,
                  kaggle_runtime=bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or
                                      Path("/kaggle/working").is_dir()),
                  thread_environment={k: os.environ[k] for k in
                                      ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")
                                      if k in os.environ})
    for name in ("numpy", "torch", "scipy"):
        try:
            record["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    binary = shutil.which("nvidia-smi")
    if binary:
        attrs = ["index","name","memory.total","driver_version"]
        try:
            output = subprocess.run([binary, "--query-gpu=" + ",".join(attrs),
                                     "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, check=True, timeout=8)
            record["gpu_inventory"] = [dict(zip(("index","name","memory_MiB","driver"),
                                                (x.strip() for x in row))) for row in csv.reader(output.stdout.splitlines())]
            record["gpu_probe"] = "nvidia-smi"
        except (OSError, subprocess.SubprocessError):
            record["gpu_probe"] = "nvidia-smi query unsuccessful"
    if torch_module is not None:
        t = torch_module
        dev = t.device(device)
        record["torch_runtime"] = dict(version=str(t.__version__), cuda_build=t.version.cuda,
                                      cudnn_version=t.backends.cudnn.version(),
                                      intraop_threads=t.get_num_threads(),
                                      interop_threads=t.get_num_interop_threads(),
                                      deterministic=t.are_deterministic_algorithms_enabled())
        if dev.type == "cuda":
            prop = t.cuda.get_device_properties(dev)
            record["torch_runtime"].update(selected_gpu=prop.name, vram_bytes=prop.total_memory,
                                           compute_capability=[prop.major, prop.minor])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(environment("local verifier inventory", precision="70 fractional bits"),
                                    indent=2) + "\n", encoding="utf-8")
