"""Fetch a SHA256-locked Windows x64 UCRT toolchain into build/msys2."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
BASE_URL = "https://repo.msys2.org/mingw/ucrt64/"


def fetch(package):
    cache = BUILD / "downloads" / package["file"]
    if not cache.exists() or hashlib.sha256(cache.read_bytes()).hexdigest() != package["sha256"]:
        with urllib.request.urlopen(BASE_URL + package["file"], timeout=90) as source:
            data = source.read(package["bytes"] + 1)
        if len(data) != package["bytes"] or hashlib.sha256(data).hexdigest() != package["sha256"]:
            raise ValueError(f"MSYS2 package hash mismatch for {cache.name}")
        cache.write_bytes(data)
    return cache


def bootstrap():
    (BUILD / "downloads").mkdir(exist_ok=True, parents=True)
    target = BUILD / "msys2"
    target.mkdir(exist_ok=True)
    packages = json.loads((ROOT / "msys2-ucrt64.lock.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for archive in pool.map(fetch, packages.values()):
            links = []
            with tarfile.open(archive, mode="r|zst") as bundle:
                for entry in bundle:
                    if not entry.name.startswith("ucrt64/"):
                        continue
                    path = (target / entry.name).resolve()
                    if not path.is_relative_to(target):
                        raise ValueError(entry.name)
                    if entry.isfile():
                        path.parent.mkdir(exist_ok=True, parents=True)
                        with path.open("wb") as output:
                            shutil.copyfileobj(bundle.extractfile(entry), output)
                    elif entry.islnk() or entry.issym():
                        base = target if entry.islnk() else path.parent
                        origin = (base / entry.linkname).resolve()
                        if not origin.is_relative_to(target):
                            raise ValueError(entry.linkname)
                        links.append((origin, path))
            for origin, path in links:
                path.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(origin, path)
    print(target / "ucrt64" / "bin" / "g++.exe")


if __name__ == "__main__":
    bootstrap()
