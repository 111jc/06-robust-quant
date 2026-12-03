"""Fetch only versioned public artifacts. Run from a Python 3.13 environment."""
import subprocess
import zipfile
import os
from pathlib import Path

from core import BIN, digest, read_json, run_logged

SRC = Path("cache/tools/llama.cpp-171527522610996f5f0acf12334e185156ca8f44")
LEAN = Path("cache/tools/lean-4.11.0-windows")


def setup():
    for filename, (url, expected) in read_json("configs/sources.json").items():
        path = Path(filename)
        if not path.exists() or digest(path) != expected:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".partial")
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "-o", tmp, url], check=True)
            if digest(tmp) != expected:
                raise ValueError(f"SHA-256 mismatch: {filename}")
            tmp.replace(path)
    for filename, folder, marker in [
        ("backend.zip", SRC.parent, SRC / "include/llama.h"),
        ("llama-win.zip", BIN, BIN / "llama-quantize.exe"),
        ("lean.zip", LEAN.parent, LEAN / "bin/lake.exe")
    ]:
        stamp = folder / (filename + ".extracted")
        if not marker.exists() or not stamp.exists():
            folder.mkdir(parents=True, exist_ok=True)
            target = str(folder.resolve())
            if os.name == "nt" and not target.startswith("\\\\"):
                target = "\\\\?\\" + target
            with zipfile.ZipFile(Path("cache/tools") / filename) as z:
                members = z.namelist()
                if filename == "backend.zip":
                    # The native bridge links the release DLLs and only needs their public headers.
                    prefixes = (SRC.name + "/include/", SRC.name + "/ggml/include/")
                    members = [name for name in members if name.startswith(prefixes)]
                z.extractall(target, members)
            if not marker.is_file():
                raise FileNotFoundError(marker)
            stamp.write_text(filename + "\n", encoding="ascii")
    if not (BIN / "rq-bridge.dll").exists() or (BIN / "rq-bridge.dll").stat().st_mtime < Path("scripts/bridge.cpp").stat().st_mtime:
        run_logged(["g++", "-std=c++17", "-O2", "-shared", "-static-libgcc", "-static-libstdc++",
                    "scripts/bridge.cpp", "-I" + str(SRC / "include"), "-I" + str(SRC / "ggml/include"),
                    str(BIN / "llama.dll"), str(BIN / "ggml.dll"), str(BIN / "ggml-base.dll"),
                    "-o", str(BIN / "rq-bridge.dll")], "logs/bridge-build.log")
    worker = BIN / "rq-bench.exe"
    if not worker.exists() or worker.stat().st_mtime < Path("scripts/bench_worker.cpp").stat().st_mtime:
        run_logged(["g++", "-std=c++17", "-O2", "-static-libgcc", "-static-libstdc++",
                    "scripts/bench_worker.cpp", str(BIN / "rq-bridge.dll"), "-lpsapi", "-o", worker],
                   "logs/bench-build.log")


if __name__ == "__main__":
    setup()
