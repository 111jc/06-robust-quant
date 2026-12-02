from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DOMAINS = ("wiki", "zh", "code")
BITS = (3, 4, 6)
BIN = Path("cache/bin")
MODELS = Path("cache/models")


def config(name="pilot"):
    return read_json(Path("configs") / (name + ".json"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def rows(path, data):
    data = list(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_logged(args, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write((json.dumps(list(map(str, args)), ensure_ascii=False) + "\n").encode())
        f.flush()
        result = subprocess.run(list(map(str, args)), stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{path}: exit {result.returncode}\n" + path.read_text(errors="replace")[-1400:])


def folders(c):
    name = c["name"]
    return (Path("results") / name, Path("cache") / name, Path("data") / name)
