"""Exploratory all-matrix Q4_K control, kept outside the preregistered contender ledger."""
import csv
from datetime import datetime,timezone

import numpy as np

from core import DOMAINS, config, digest, folders, read_json, rows, write_json
from export import TYPES, Index, quantize
from metrics import evaluate


def prepare(c):
    r,cache,data=folders(c)
    path=cache/"global-Q4_K.gguf"
    quantize(path,["--pure","--token-embedding-type","q4_K","--output-tensor-type","q4_K",
               "--tensor-type",r"^blk\.[0-9]+\.(attn_qkv|attn_output|ffn_up|ffn_down)\.weight$=q4_K"],
             c["name"]+"-all-matrix-Q4")
    idx=Index(path)
    assert sum(len(t.dims)==2 for t in idx.order)==26
    assert all(TYPES[t.kind]==("Q4_K" if len(t.dims)==2 else "F32") for t in idx.order)
    write_json(r/"global-uniform-freeze.json",dict(utc=datetime.now(timezone.utc).isoformat(),
           sha256=digest(path),file_bytes=idx.size,matrices_q4=26,vectors_f32=50,
           protocol_sha256=digest("configs/global-controls.md"),manifest_sha256=digest(data/"manifest.csv")))


def score(c):
    r,cache,data=folders(c)
    path=cache/"global-Q4_K.gguf"
    frozen=read_json(r/"global-uniform-freeze.json")
    assert digest(path)==frozen["sha256"] and digest(data/"manifest.csv")==frozen["manifest_sha256"]
    docs=[d for d in read_json(cache/"samples.json") if d["split"] in ("test","ood")]
    rows(r/"global-uniform-docs.csv",evaluate(path,c,docs,"global-Q4_K",cache/"ref"))


def report(c):
    from analyze import read,conf
    r,_,_=folders(c)
    docs=read(r/"global-uniform-docs.csv"); test=read(r/"test-docs.csv")
    chosen=next(p for p in read(r/"plans.csv") if p["budget"]=="primary" and p["method"]=="robust")["model"]
    rng=np.random.default_rng(c["bootstrap_seed"])
    a,b=[],[]
    group={}
    for d in (*DOMAINS,"books"):
        s=sorted((x for x in docs if x["domain"]==d),key=lambda x:x["uid"])
        t=sorted((x for x in test if x["model"]==chosen and x["domain"]==d),key=lambda x:x["uid"])
        assert [x["uid"] for x in s]==[x["uid"] for x in t]
        x=np.array([float(p["delta_nll"]) for p in s]);y=np.array([float(p["delta_nll"]) for p in t])
        ix=rng.integers(0,len(x),size=(c["bootstrap"],len(x)),dtype=np.int32)
        group[d]=x.mean()
        if d in DOMAINS:
            a.append(x[ix].mean(1));b.append(y[ix].mean(1))
    bench=read(r/"global-uniform-bench.csv")
    primary=next(row for row in read(r/"quality-curve.csv") if row["budget"]=="primary" and row["method"]=="robust")
    base=max(group[d] for d in DOMAINS)
    delta=float(primary["worst"])-base
    frozen=read_json(r/"global-uniform-freeze.json")
    rec=dict(**group,average=np.mean([group[d] for d in DOMAINS]),worst=base,difference=delta,
             relative_percent=delta/base*100,ci=conf(np.max(b,axis=0)-np.max(a,axis=0)),bytes=frozen["file_bytes"])
    for col in ["load_peak_bytes","prefill_ms","decode_ms_per_token"]:
        rec[col]=float(np.median([float(t[col]) for t in bench]))
    write_json(r/"global-uniform-summary.json",rec)


if __name__=="__main__":
    import sys
    {"prepare":prepare,"score":score,"report":report}[sys.argv[1]](config("confirmatory"))
