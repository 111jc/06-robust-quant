"""Expose actual component bytes, solver ties, calibration costs and single-draw plans."""
from collections import defaultdict
from math import prod

import numpy as np

from allocate import greedy_mq
from analyze import read
from core import BITS, DOMAINS, config, folders, rows
from experiment import path_for
from export import Banks, Index


def audit(c):
    result,cache,_=folders(c)
    item=read(result/"models.csv")
    names=[r["model"] for r in item]
    if (cache/"global-Q4_K.gguf").exists():
        names.append("global-Q4_K")
    components=[]
    # (weights per native block, quantized code bytes, scale/min bytes)
    layout={8:(32,32,2),10:(256,64,20),11:(256,96,14),12:(256,128,16),
            13:(256,160,16),14:(256,192,18)}
    for label in names:
        idx=Index(path_for(c,label))
        values=dict(preamble_and_kv=idx.metadata_end,tensor_directory=idx.directory_end-idx.metadata_end,
                    header_pad=idx.data-idx.directory_end,float_vectors=0,float_matrices=0,
                    quant_codes=0,quant_scales_and_mins=0,tensor_alignment_pad=0)
        for t in idx.order:
            n=prod(t.dims)
            if t.kind in (0,1):
                size=n*(4 if t.kind==0 else 2)
                values["float_vectors" if len(t.dims)==1 else "float_matrices"]+=size
            else:
                group,code,scale=layout[t.kind]
                assert n%group==0
                count=n//group; size=count*(code+scale)
                values["quant_codes"]+=count*code
                values["quant_scales_and_mins"]+=count*scale
            values["tensor_alignment_pad"]+=t.span-size
            assert 0<=t.span-size<idx.alignment
        assert sum(values.values())==idx.size
        components.append(dict(model=label,**values,actual_file_bytes=idx.size))
    rows(result/"byte-breakdown.csv",components)
    plans=read(result/"plans.csv"); enumeration=read(result/"enumeration.csv")
    frontier=[]
    for p in plans:
        if p["method"] not in ("robust","mean"):
            continue
        sel=next(r for r in enumeration if r["model"]==p["model"])
        feasible=[r for r in enumeration if int(r["file_bytes"])<=int(p["cap"])]
        key="max_nanonats" if p["method"]=="robust" else "sum_nanonats"
        scores=sorted({int(r[key])for r in feasible})
        vals=np.array([[int(r[d]) for d in DOMAINS] for r in feasible])
        par=sum(not ((np.all(vals<=v,axis=1)) & np.any(vals<v,axis=1)).any() for v in vals)
        frontier.append(dict(budget=p["budget"],method=p["method"],model=p["model"],feasible=len(feasible),
                    pareto_efficient=int(par),ties_at_min=sum(int(r[key])==scores[0] for r in feasible),
                    rounded_objective=scores[0],gap_to_next_distinct=scores[1]-scores[0] if len(scores)>1 else "",
                    worst_calibration_domain=max(DOMAINS,key=lambda d:int(sel[d]))))
    rows(result/"proxy-frontier.csv",frontier)
    mg=read(result/"mean-field-docs.csv")
    by=defaultdict(list)
    for row in mg:
        by[int(row["draw"]),int(row["layer"]),int(row["bits"])].append(float(row["nmse"]))
    banks=Banks()
    drawplans=[]
    for draw in range(c["mc_draws"]):
        m={(i,b):np.mean(by[draw,i,b]) for i in range(6) for b in BITS}
        for key,cap in banks.budgets().items():
            p=greedy_mq(m,banks,cap,c["tail_gamma"])
            drawplans.append(dict(draw=draw,budget=key,plan="".join(map(str,p)),file_bytes=banks.size(p)))
    unique=len({(row["layer"],row["upstream"])for row in mg})
    n=3*c["cal_per_domain"]
    blanks=[
        dict(method="robust and mean (shared)",cal_docs=n,model_configurations=19,document_forwards=19*n,
             details="18 isolated candidates plus the reusable F16 reference"),
        dict(method="MixQuant adaptation",cal_docs=n,model_configurations=4*unique,document_forwards=4*unique*n,
             details="distinct (layer,prefix) x (F16 plus three candidates); block output consumed"),
        dict(method="native preset",cal_docs=0,model_configurations=0,document_forwards=0,details="weight-only preset"),
        dict(method="native target-size",cal_docs=n,model_configurations=1,document_forwards=n,
             details="n consecutive 64-token imatrix chunks; format scoring and encoding additional")
    ]
    rows(result/"calibration-effort.csv",blanks)
    rows(result/"mix-single-draw-plans.csv",drawplans)
    banks.close()


if __name__=="__main__":
    import sys
    audit(config(sys.argv[1] if len(sys.argv)>1 else "pilot"))
