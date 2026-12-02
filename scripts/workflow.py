"""Entrypoint for a fresh reproduction. Verifying a delivered run does not need model weights."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from core import ROOT, config, digest, folders, read_json, write_json


def run(c):
    from setup import setup
    setup()
    from data import build
    from calibrate import isolated, mean_field
    from allocate import allocate
    from experiment import export_freeze, holdout
    from bench import benchmark
    from analyze import summarize
    from certificate import make
    from audit_tables import audit
    import global_uniform
    from check_weights import verify as weights
    sys.path.insert(0,str(ROOT/"tests"))
    from checks import check
    from capture_check import check as capture_check
    from native_nll import check as native_nll_check
    result,cache,_=folders(c)
    result.mkdir(parents=True,exist_ok=True)
    times={}
    stages=[("publisher_weights",weights),("splits",lambda: build(c)),("checks",lambda: check(c))]
    if c["name"]=="pilot":
        stages.extend([("native_nll_parity",native_nll_check),("hidden_tensor_parity",capture_check)])
    stages.extend([("isolated_calibration",lambda: isolated(c)),("mean_field",lambda: mean_field(c)),
        ("allocate",lambda: allocate(c)),("export_and_freeze",lambda: export_freeze(c))])
    if c["name"]=="confirmatory":
        stages.append(("all_matrix_Q4_freeze",lambda: global_uniform.prepare(c)))
    stages.append(("test",lambda: holdout(c)))
    if c["name"]=="confirmatory":
        stages.append(("all_matrix_Q4_test",lambda: global_uniform.score(c)))
    else:
        from head_diagnostic import diagnostic
        stages.append(("head_swap_dev",lambda: diagnostic(c)))
    stages.extend([("byte_and_proxy_audit",lambda: audit(c)),("system_benchmark",lambda: benchmark(c)),("analysis",lambda: summarize(c)),
                   ("certificate_source",lambda: make(c))])
    if c["name"]=="confirmatory":
        stages.append(("all_matrix_Q4_report",lambda: global_uniform.report(c)))
    for label,action in stages:
        t=time.perf_counter()
        action()
        times[label]=time.perf_counter()-t
        write_json(cache/"workflow-time.json",times)
        print(f"{label} completed in {times[label]:.1f}s",flush=True)


def verify(c):
    # Only small public files are needed here. No native model library is imported.
    from analyze import read
    from collections import Counter, defaultdict
    import itertools
    import numpy as np
    result,_,data=folders(c)
    for p,sha in read_json(result/"freeze.json")["files"].items():
        assert digest(p)==sha,p
    manifests=read(data/"manifest.csv")
    assert len({(r["domain"],r["group"]) for r in manifests})==len(manifests)
    assert len({r["token_sha256"] for r in manifests})==len(manifests)
    per={(int(r["layer"]),int(r["bits"]),r["domain"]):int(r["per_token_kl_nanonats"])
         for r in read(result/"sensitivity.csv")}
    cost=read_json(result/"byte-model.json")
    expected={}
    for bits in itertools.product([3,4,6],repeat=6):
        label="".join(map(str,bits))
        sums=[sum(per[i,b,d] for i,b in enumerate(bits)) for d in ("wiki","zh","code")]
        n=cost["fixed_with_header"]+sum(cost["per_block"][i][str(b)] for i,b in enumerate(bits))
        expected[label]=(n,max(sums),sum(sums))
    saved=read(result/"enumeration.csv")
    assert len(saved)==len(expected)==729
    for row in saved:
        assert expected[row["model"]]==tuple(int(row[f]) for f in ("file_bytes","max_nanonats","sum_nanonats"))
    plans=read(result/"plans.csv")
    physical={r["model"]:r for r in read(result/"models.csv")}
    for row in plans:
        if row["model"].isdigit():
            assert expected[row["model"]][0]==int(physical[row["model"]]["file_bytes"])
        if row["method"] in ("robust","mean","robust-exact","mean-exact"):
            budget=int(row["cap"]); ix=1 if row["method"].startswith("robust") else 2
            options=[(v[ix],k) for k,v in expected.items() if (v[0]==budget if row["method"].endswith("exact") else v[0]<=budget)]
            assert min(options)[1]==row["model"]
    test=read(result/"test-docs.csv")
    ids={r["uid"] for r in manifests if r["split"] in ("test","ood")}
    assert len(test)==len(ids)*len(physical)
    assert len({(r["model"],r["uid"]) for r in test})==len(test)
    groups=defaultdict(list)
    for row in test:
        assert row["uid"] in ids
        a,b,dx=map(float,(row["nll"],row["ref_nll"],row["delta_nll"]))
        assert abs(a-b-dx)<1e-9 and int(row["n"])==c["score_tokens"]
        groups[row["model"],row["domain"]].append(dx)
    for r in read(result/"quality-curve.csv"):
        worst=max(np.mean(groups[r["model"],d]) for d in ("wiki","zh","code"))
        assert np.isclose(worst,float(r["worst"]),rtol=0,atol=1e-10)
    bench=read(result/"bench.csv")
    assert Counter(r["model"] for r in bench)=={m:c["bench_rounds"] for m in physical}
    for m in physical:
        assert sorted(int(r["round"]) for r in bench if r["model"]==m)==list(range(c["bench_rounds"]))
    probes=read(result/"test-isolation.csv")
    assert len(probes)==22*3*c["test_per_domain"]
    decomposition=read(result/"byte-breakdown.csv")
    for row in decomposition:
        assert sum(int(v) for k,v in row.items() if k not in ("model","actual_file_bytes"))==int(row["actual_file_bytes"])
    # Re-derive both maxima per replicate directly from paired document IDs.
    rng=np.random.default_rng(c["bootstrap_seed"])
    indices=[rng.integers(0,c["test_per_domain"],size=(c["bootstrap"],c["test_per_domain"]),dtype=np.int32)
             for _ in range(3)]
    per_model={}
    for label in sorted({r["model"] for r in plans if r["method"] in ("robust","mean")}):
        samples=[]
        for d,ix in zip(("wiki","zh","code"),indices,strict=True):
            docs=sorted((r for r in test if r["model"]==label and r["domain"]==d),key=lambda r:r["uid"])
            x=np.array([float(r["delta_nll"]) for r in docs])
            samples.append(x[ix].mean(1))
        per_model[label]=np.max(samples,axis=0)
    for row in read(result/"contrasts.csv"):
        if row["method"]=="mean":
            dx=per_model[row["robust"]]-per_model[row["baseline"]]
            assert np.allclose(np.quantile(dx,[.025,.975]),[float(row["ci_low"]),float(row["ci_high"])],atol=1e-12,rtol=0)
    if c["name"]=="confirmatory":
        global_meta=read_json(result/"global-uniform-freeze.json")
        assert global_meta["matrices_q4"]==26 and global_meta["manifest_sha256"]==digest(data/"manifest.csv")
        assert {r["uid"] for r in read(result/"global-uniform-docs.csv")}==ids
        assert len(read(result/"global-uniform-bench.csv"))==c["bench_rounds"]
    print(f"{c['name']}: {len(expected)} assignments, {len(physical)} native files, {len(test)} held-out rows, {len(bench)} fresh-process measurements verified.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["run","verify","tables"])
    ap.add_argument("profile",choices=["pilot","confirmatory"])
    args=ap.parse_args()
    c=config(args.profile)
    if args.action=="run":
        run(c)
    elif args.action=="verify":
        verify(c)
    else:
        from analyze import summarize
        summarize(c)
