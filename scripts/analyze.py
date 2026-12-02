import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from core import DOMAINS, folders, read_json, rows


def read(path):
    with Path(path).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def conf(values):
    return tuple(float(v) for v in np.quantile(values,[0.025,0.975]))


def summarize(c, with_cost=True):
    result,_,_=folders(c)
    plans=read(result/"plans.csv")
    test=read(result/"test-docs.csv")
    models={r["model"]:r for r in read(result/"models.csv")}
    domains=(*DOMAINS,"books")
    nested=defaultdict(dict)
    for r in test:
        nested[r["model"],r["domain"]][r["uid"]]=r
    uids={d:sorted(nested["f16",d]) for d in domains}
    rng=np.random.default_rng(c["bootstrap_seed"])
    samples={d:rng.integers(0,len(ids),size=(c["bootstrap"],len(ids)),dtype=np.int32) for d,ids in uids.items()}
    def vec(m,d,field):
        return np.array([float(nested[m,d][key][field]) for key in uids[d]])
    q, draws, detailed, domain_draws={}, {}, [], {}
    for label,mod in models.items():
        stats={}
        marginal=[]
        for d in domains:
            delta=vec(label,d,"delta_nll")
            b=delta[samples[d]].mean(axis=1)
            domain_draws[label,d]=b
            lo,hi=conf(b)
            detailed.append(dict(model=label,domain=d,documents=len(delta),tokens=len(delta)*c["score_tokens"],
                f16_nll=vec(label,d,"ref_nll").mean(),nll=vec(label,d,"nll").mean(),delta_nll=delta.mean(),
                ci_low=lo,ci_high=hi,heldout_joint_kl=vec(label,d,"kl").mean()))
            stats[d]=float(delta.mean())
            if d in DOMAINS:
                marginal.append(b)
        draws[label]=np.max(marginal,axis=0)
        domain_draws[label,"average"]=np.mean(marginal,axis=0)
        worst_domain=max(DOMAINS,key=stats.get)
        q[label]=dict(**stats,worst_domain=worst_domain,worst=stats[worst_domain],
                      average=np.mean([stats[d] for d in DOMAINS]),file_bytes=int(mod["file_bytes"]))
    rows(result/"quality-by-domain.csv",detailed)
    costs={}
    if with_cost:
        raw=read(result/"bench.csv")
        for label in models:
            rr=[r for r in raw if r["model"]==label]
            assert len(rr)==c["bench_rounds"] and len({r["round"] for r in rr})==len(rr)
            costs[label]={key:float(np.median([float(r[key]) for r in rr])) for key in
                           ["prefill_ms","decode_ms_per_token","load_peak_bytes","preload_peak_bytes","load_ms"]}
            costs[label]["rounds"]=len(rr)
        rows(result/"costs.csv",[dict(model=k,**v) for k,v in costs.items()])
    curve=[]
    for p in plans:
        m=p["model"]
        lo,hi=conf(draws[m])
        curve.append(dict(**p,**q[m],worst_low=lo,worst_high=hi,
                          over_bytes=max(0,q[m]["file_bytes"]-int(p["cap"])),**costs.get(m,{})))
    rows(result/"quality-curve.csv",curve)
    contrasts=[]
    subgroups=[]
    rng_cost=np.random.default_rng(405)
    bix=rng_cost.integers(c["bench_rounds"],size=(c["bootstrap"],c["bench_rounds"]))
    for p in plans:
        k,comp=p["budget"],p["model"]
        target_method="robust-exact" if p["method"].endswith("-exact") else "robust"
        target=next(a["model"] for a in plans if a["budget"]==k and a["method"]==target_method)
        diff=q[target]["worst"]-q[comp]["worst"]
        lo,hi=conf(draws[target]-draws[comp])
        denom=q[comp]["worst"]
        for group in (*domains,"average"):
            base=q[comp][group]
            delta=q[target][group]-base
            lower,upper=conf(domain_draws[target,group]-domain_draws[comp,group])
            subgroups.append(dict(budget=k,method=p["method"],group=group,baseline=base,
                            robust=q[target][group],difference=delta,ci_low=lower,ci_high=upper,
                            relative_percent=(100*delta/base if base>0 else "")))
        costdiff={}
        if with_cost:
            for key in ["prefill_ms","decode_ms_per_token","load_peak_bytes"]:
                x=np.array([float(r[key]) for r in sorted(raw,key=lambda rr:int(rr["round"])) if r["model"]==target])
                y=np.array([float(r[key]) for r in sorted(raw,key=lambda rr:int(rr["round"])) if r["model"]==comp])
                dx=np.median(x[bix],axis=1)-np.median(y[bix],axis=1)
                costdiff[key+"_difference"]=np.median(x)-np.median(y)
                costdiff[key+"_ci_low"],costdiff[key+"_ci_high"]=conf(dx)
        contrasts.append(dict(budget=k,cap=p["cap"],method=p["method"],baseline=comp,robust=target,
                  baseline_worst=denom,robust_worst=q[target]["worst"],difference=diff,ci_low=lo,ci_high=hi,
                  relative_percent=(100*diff/denom if denom>0 else ""),baseline_bytes=q[comp]["file_bytes"],
                  robust_bytes=q[target]["file_bytes"],baseline_over=max(0,q[comp]["file_bytes"]-int(p["cap"])),
                  average_difference=q[target]["average"]-q[comp]["average"],**costdiff))
    rows(result/"contrasts.csv",contrasts)
    rows(result/"paired-by-domain.csv",subgroups)
    additive(c,q,nested,uids,samples)
    plot(c,curve)
    return curve,contrasts


def additive(c,q,nested,uids,samples):
    result,_,_=folders(c)
    singles=read(result/"test-isolation.csv")
    s={(r["model"],r["uid"]):float(r["kl"]) for r in singles}
    table={(int(r["layer"]),int(r["bits"]),r["domain"]):float(r["per_token_kl_nanonats"])/1e9
           for r in read(result/"sensitivity.csv")}
    interaction=[]
    for i,j in [(0,1),(2,3),(4,5)]:
        for d in DOMAINS:
            diffs=np.array([s[f"pair{i}{j}",u]-s[f"s{i}-3",u]-s[f"s{j}-3",u] for u in uids[d]])
            lo,hi=conf(diffs[samples[d]].mean(1))
            interaction.append(dict(first=i,second=j,domain=d,mean_pair_minus_singles=diffs.mean(),ci_low=lo,ci_high=hi))
    rows(result/"pair-interactions.csv",interaction)
    add=[]
    for m in q:
        if not m.isdigit():
            continue
        for d in DOMAINS:
            pred=np.array([sum(s[f"s{i}-{b}",u] for i,b in enumerate(m)) for u in uids[d]])
            exterior=np.array([s["exterior",u] for u in uids[d]])
            joint=np.array([float(nested[m,d][u]["kl"]) for u in uids[d]])
            residual=joint-pred-exterior
            lo,hi=conf(residual[samples[d]].mean(1))
            add.append(dict(model=m,domain=d,cal_sum=sum(table[i,int(b),d] for i,b in enumerate(m)),
                       heldout_isolated_sum=pred.mean(),heldout_fixed_only=exterior.mean(),heldout_joint=joint.mean(),
                       total_minus_block_sum=(joint-pred).mean(),interaction_residual=residual.mean(),
                       residual_ci_low=lo,residual_ci_high=hi))
    rows(result/"additivity.csv",add)


def plot(c,curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    result,_,_=folders(c)
    fig,axs=plt.subplots(1,3,figsize=(13.8,4.1),constrained_layout=True,
                         gridspec_kw={"width_ratios":[1.45,.85,1.10]})
    a,external,b=axs
    primary=next(float(r["cap"]) for r in curve if r["budget"]=="primary")
    palette={"robust":"#12645b","mean":"#b44f22","mixquant-adapt":"#5365a2","target-size":"#79508a"}
    marks={"robust":"o","mean":"x","mixquant-adapt":"^","target-size":"s"}
    for method,col in palette.items():
        rr=[r for r in curve if r["method"]==method]
        rr.sort(key=lambda r:float(r["cap"]))
        ax=external if method=="target-size" else a
        ax.plot([r["file_bytes"]/1e6 for r in rr],[r["worst"] for r in rr],marker=marks[method],
               label=method,color=col,alpha=.86,ms=5,lw=1.2)
        if method in ("robust","target-size"):
            for point in rr:
                ax.vlines(point["file_bytes"]/1e6,point["worst_low"],point["worst_high"],
                          color=col,lw=.9,alpha=.6)
        b.plot([int(r["cap"])/1e6 for r in rr],[(r["file_bytes"]-int(r["cap"]))/1000 for r in rr],
               marker=marks[method],color=col,lw=1.2,ms=5)
    for p in [r for r in curve if r["budget"]=="primary" and (r["method"].startswith("uniform-Q") or r["method"]=="Q4_K_M")]:
        v=p["file_bytes"]/1e6; y=p["worst"]
        a.scatter(v,y,s=42,marker="D",facecolor=("none" if p["over_bytes"] else "#303942"),edgecolor="#303942")
        a.annotate(p["method"].replace("uniform-",""),(v,y),xytext=(3,6),textcoords="offset points",fontsize=7)
    a.axvline(primary/1e6,color=".55",lw=.8,ls=":")
    external.axvline(primary/1e6,color=".55",lw=.8,ls=":")
    a.set(xlabel="Exported file size (decimal MB)",ylabel="Worst test NLL increase (nat/token)")
    external.set(xlabel="Exported file size (decimal MB)",ylabel="Worst test NLL increase (nat/token)")
    a.set_title("Block plans and preset",loc="left",fontsize=11)
    external.set_title("Native target-size",loc="left",fontsize=11)
    b.set_title("Budget accounting",loc="left",fontsize=11)
    b.axhline(0,color=".4",lw=1)
    b.set(xlabel="Byte cap (decimal MB)",ylabel="Actual size minus cap (kB)")
    for ax in axs:
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    a.legend(fontsize=8)
    fig.savefig(result/"size-quality.png",dpi=170)
    plt.close(fig)
