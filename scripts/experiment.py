import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from calibrate import probes
from core import BIN, BITS, DOMAINS, MODELS, digest, folders, read_json, rows, run_logged, write_json
from export import BASE, PRESET, Banks, quantize, tensor_report
from metrics import evaluate


def plan_rows(c):
    with (folders(c)[0] / "plans.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def path_for(c, label):
    if label == "f16":
        return BASE
    if label == "preset":
        return PRESET
    if label in ["333333","444444","666666"]:
        return MODELS / ("u" + label[0] + ".gguf")
    return folders(c)[1]/(label+".gguf")


def automatic(c):
    _,cache,_ = folders(c)
    banks = Banks()
    imp = cache/"imatrix.gguf"
    if not imp.exists():
        run_logged([BIN/"llama-imatrix.exe","-m",BASE,"-f",cache/"imatrix-input.txt","-o",imp,
                    "-ngl","0","-t",c["threads"],"-tb",c["threads"],"-c","64","-b","64","-ub","64",
                    "--process-output"], "logs/imatrix-"+c["name"]+".log")
    for k,cap in banks.budgets().items():
        path = path_for(c,"auto-"+k)
        if not path.exists():
            quantize(path,["--imatrix",imp,"--target-size",str(cap),"--state-file",cache/"auto-state"], c["name"]+"-auto-"+k)
    banks.close()


def export_freeze(c):
    result, cache, data = folders(c)
    plans = plan_rows(c)
    banks = Banks()
    automatic(c)
    models, tensors = [], []
    labels = sorted({"f16"} | {p["model"] for p in plans})
    for label in labels:
        path = path_for(c,label)
        if label.isdigit():
            bits = list(map(int,label))
            if not path.exists():
                banks.native_plan(bits,path,c["name"]+"-"+label)
            assert path.stat().st_size == banks.size(bits)
        layout = tensor_report(path)
        models.append(dict(model=label,file_bytes=path.stat().st_size,sha256=digest(path),
                           header_with_padding=layout[0]["offset"],n_tensors=len(layout)))
        tensors.extend(dict(model=label,**t) for t in layout)
    banks.close()
    rows(result/"models.csv",models)
    rows(result/"tensor-layouts.csv",tensors)
    dev = [r for r in read_json(cache/"samples.json") if r["split"] == "dev"]
    records = []
    names = ["f16"] + sorted({p["model"] for p in plans if p["budget"]=="primary" and
                             p["method"] in {"robust","mean","mixquant-adapt","Q4_K_M","target-size"}})
    for label in names:
        records.extend(evaluate(path_for(c,label),c,dev,label,cache/"ref"))
    rows(result/"dev-docs.csv",records)
    assert all(r["kl"]==r["delta_nll"]==0 for r in records if r["model"]=="f16")
    seal_inputs = ["PREREGISTRATION.md","protocol-addendum.md","configs/continuation.md",
                   "configs/"+c["name"]+".json","configs/sources.json",data/"manifest.csv",
                   result/"checks.json",result/"plans.csv",result/"sensitivity.csv",result/"models.csv",
                   result/"mean-field-docs.csv",result/"dev-docs.csv",result/"byte-model.json"]
    write_json(result/"freeze.json",{"utc_before_test":datetime.now(timezone.utc).isoformat(),
               "files":{Path(p).as_posix():digest(p) for p in seal_inputs}})


def check_seal(c):
    result,_,_ = folders(c)
    seal=read_json(result/"freeze.json")
    for name,expected in seal["files"].items():
        assert digest(name)==expected, f"frozen input changed: {name}"
    for item in csv.DictReader((result/"models.csv").open(encoding="utf-8")):
        assert digest(path_for(c,item["model"]))==item["sha256"], item["model"]


def holdout(c):
    result,cache,_=folders(c)
    check_seal(c)
    use=[r for r in read_json(cache/"samples.json") if r["split"] in ("test","ood")]
    labels=["f16"] + sorted({p["model"] for p in plan_rows(c)})
    # Atomic model-sized checkpoints allow process restarts after interruption.
    identity=json.dumps(read_json(result/"freeze.json")["files"],sort_keys=True).encode()
    partial=cache/"holdout-parts"/hashlib.sha256(identity).hexdigest()[:16]
    partial.mkdir(parents=True,exist_ok=True)
    records=[]
    for label in labels:
        dest=partial/(label+".json")
        missing_refs=label=="f16" and any(not (cache/"ref"/(r["uid"]+".npy")).exists() for r in use)
        if not dest.exists() or missing_refs:
            start=time.perf_counter()
            values=evaluate(path_for(c,label),c,use,label,cache/"ref")
            write_json(dest,values)
            print(f"holdout {label} {time.perf_counter()-start:.2f}s",flush=True)
        records.extend(read_json(dest))
    rows(result/"test-docs.csv",records)
    base_use=[r for r in use if r["domain"] in DOMAINS]
    measurements=[]
    banks=Banks()
    scratch=cache/"heldout-probe.gguf"
    for name,plan,outer in probes():
        dest=partial/("probe-"+name+".json")
        if not dest.exists():
            start=time.perf_counter()
            banks.assemble(scratch,plan,outer)
            write_json(dest,evaluate(scratch,c,base_use,name,cache/"ref"))
            print(f"heldout probe {name} {time.perf_counter()-start:.2f}s",flush=True)
        measurements.extend(read_json(dest))
    rows(result/"test-isolation.csv",measurements)
    banks.close()
