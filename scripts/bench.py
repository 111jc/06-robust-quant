"""Time each file in a native, newly launched process; pair runs by randomized round."""
import argparse
import csv
import json
import os
import random
import subprocess
from collections import defaultdict

import psutil

from core import BIN, config, digest, folders, read_json, rows
from experiment import path_for


def token_file(c):
    _,cache,_=folders(c)
    docs=read_json(cache/"samples.json")
    workload=[next(r for r in docs if r["domain"]=="wiki" and r["split"]=="dev" and r["rank"]==i)
              for i in [0,1]]
    tokens=workload[0]["ids"][:c["input_tokens"]] + workload[1]["ids"][:c["decode_tokens"]]
    header=[c[k] for k in ("threads","context","input_tokens","decode_tokens")]
    path=cache/"bench-input.txt"
    path.write_text(" ".join(map(str,header+tokens)),encoding="ascii")
    return path


def cpu_set(c):
    allowed=sorted(psutil.Process().cpu_affinity())
    cores=allowed[::2][:c["threads"]]
    return cores if len(cores)==c["threads"] else allowed[:c["threads"]]


def one(path,input_file,cores):
    mask=sum(1 << i for i in cores)
    env=dict(os.environ,OMP_WAIT_POLICY="PASSIVE",KMP_BLOCKTIME="0")
    job=subprocess.run([str(BIN/"rq-bench.exe"),str(path),str(input_file),str(mask)],
               check=True,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env)
    result=json.loads(job.stdout.strip().splitlines()[-1])
    return dict(logical_cpus=",".join(map(str,cores)),**result)


def benchmark(c):
    benchmark_profiles([c])


def benchmark_profiles(profiles):
    rng=random.Random(99117)
    files=defaultdict(list)
    output=defaultdict(list)
    inputs={}
    for c in profiles:
        result,_,_=folders(c)
        inputs[c["name"]]=token_file(c)
        with (result/"models.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                files[r["sha256"]].append((c,r["model"],path_for(c,r["model"])))
        if (result/"global-uniform-freeze.json").exists():
            global_hash=read_json(result/"global-uniform-freeze.json")["sha256"]
            files[global_hash].append((c,"global-Q4_K",path_for(c,"global-Q4_K")))
    assert len({digest(p)for p in inputs.values()})==1
    cores=cpu_set(profiles[0])
    for iteration in range(max(c["bench_rounds"] for c in profiles)):
        order=[key for key,aliases in sorted(files.items()) if any(iteration<c["bench_rounds"] for c,_,_ in aliases)]
        rng.shuffle(order)
        for order_index,sha in enumerate(order):
            aliases=[(c,label,path) for c,label,path in files[sha] if iteration<c["bench_rounds"]]
            c,_,path=aliases[0]
            rec=one(path,inputs[c["name"]],cores)
            for c,label,_ in aliases:
                output[c["name"]].append(dict(round=iteration,order=order_index,model=label,sha256=sha,**rec))
        for c in profiles:
            rowset=output[c["name"]]
            rows(folders(c)[0]/"bench.csv",[r for r in rowset if r["model"]!="global-Q4_K"])
            extra=[r for r in rowset if r["model"]=="global-Q4_K"]
            if extra:
                rows(folders(c)[0]/"global-uniform-bench.csv",extra)
        print(f"system benchmark round {iteration+1}, {len(order)} distinct files",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--one")
    p.add_argument("--config",default="pilot",choices=["pilot","confirmatory","both"])
    args=p.parse_args()
    if args.config=="both":
        benchmark_profiles([config(),config("confirmatory")])
    else:
        c=config(args.config)
        if args.one:
            print(json.dumps(one(path_for(c,args.one),token_file(c),cpu_set(c))))
        else:
            benchmark(c)
