"""Rebuild this edition's shared tables and vector figure from document and timing logs."""
from pathlib import Path
import numpy as np
from analyze import read, summarize
from core import config, rows

OUT=Path("paper/edition")
R=Path("results/confirmatory")
def value(row,key,n=4):
    return f"{float(row[key]):.{n}f}"
def fmt(x,n=4):
    return f"{float(x):.{n}f}"
def interval(r):
    return f"[{value(r,'ci_low')}, {value(r,'ci_high')}]"
def texrow(cells):
    return " & ".join(map(str,cells))+r" \\"
def write():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("pilot","confirmatory"):
        summarize(config(name))
    rr=read(R/"quality-curve.csv")
    dd=read(R/"contrasts.csv")
    primary={r["method"]:r for r in rr if r["budget"]=="primary"}
    diffs={r["method"]:r for r in dd if r["budget"]=="primary"}
    names={"robust":r"\D{Worst-domain}{最坏域}","mean":r"\D{Mean-domain}{平均域}",
           "Q4_K_M":r"\texttt{Q4\_K\_M}","mixquant-adapt":r"MixQuant\D{ adaptation}{ 适配}",
           "uniform-Q3_K":r"\D{Uniform}{块统一} Q3","uniform-Q4_K":r"\D{Uniform}{块统一} Q4",
           "uniform-Q6_K":r"\D{Uniform}{块统一} Q6$^\dagger$","target-size":r"\D{Native size target}{原生目标大小}"}
    table=[]; costs=[]
    for key,label in names.items():
        r=primary[key]; d=diffs[key]
        table.append(texrow([label,*[value(r,k) for k in ("wiki","zh","code","average","worst")],
                         value(d,"difference"),value(d,"relative_percent",1),interval(d)]))
        costs.append(texrow([label,f"{int(r['file_bytes']):,}",fmt(float(r["load_peak_bytes"])/2**20,1),
                    value(r,"prefill_ms",2),value(r,"decode_ms_per_token",2)]))
    f=next(r for r in read(R/"costs.csv") if r["model"]=="f16")
    files=read(R/"models.csv")
    costs.insert(0,texrow(["F16",f"{int(next(x['file_bytes'] for x in files if x['model']=='f16')):,}",
                           fmt(float(f["load_peak_bytes"])/2**20,1),value(f,"prefill_ms",2),value(f,"decode_ms_per_token",2)]))
    bs=[]; points=[]
    for key in ["low","uniform4","primary","high"]:
        r=next(x for x in dd if x["budget"]==key and x["method"]=="mean")
        bs.append(texrow([f"{int(r['cap']):,}",r["robust"],r["baseline"],value(r,"difference"),interval(r)]))
        points.append({k:r[k] for k in ["cap","difference","ci_low","ci_high"]})
    resid=[]
    for r in read(R/"additivity.csv"):
        if r["model"]==primary["robust"]["model"]:
            label={"wiki":r"\D{Wiki}{维基}","zh":r"\D{Chinese}{中文}","code":r"\D{Code}{代码}"}[r["domain"]]
            resid.append(texrow([label,*[value(r,k) for k in ("cal_sum","heldout_isolated_sum","heldout_fixed_only","heldout_joint","interaction_residual")]]))
    content="\n".join(r"\newcommand{\%s}{%%"%key+"\n"+"\n".join(data)+"\n}" for key,data in
              [("QualityRows",table),("CostRows",costs),("BudgetRows",bs),("ResidualRows",resid)])
    (OUT/"tables.tex").write_text(content+"\n",encoding="utf-8",newline="\n")
    rows(OUT/"figure-data.csv",points)
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig,ax=plt.subplots(figsize=(3.40,1.65),layout="constrained")
    ax.axvspan(-.02,.02,color="#dbece8")
    ax.axvline(0,color="#6b7a78",lw=.7)
    for i,r in enumerate(points):
        lo,hi,pt=(float(r[k]) for k in ("ci_low","ci_high","difference"))
        ax.hlines(i,lo,hi,linewidth=1.7,color="#23635d")
        ax.plot(pt,i,"o",color="#174740",ms=4)
    ax.set_yticks(range(4),[f"{int(r['cap'])/1e6:.2f}" for r in points])
    ax.invert_yaxis()
    ax.set_xlabel(r"$W_{\rm max}-W_{\rm mean}$ (nat/token)")
    ax.set_xticks([-.12,-.08,-.04,0,.04])
    ax.set_ylabel(r"$B$ (MB)")
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"budget-effect.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__=="__main__":
    write()
