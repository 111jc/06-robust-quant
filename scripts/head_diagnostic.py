"""Post-pilot diagnostic on development documents only; these swapped models are not contenders."""
import mmap

from core import config, folders, read_json, rows
from experiment import path_for
from export import Banks, Index
from metrics import evaluate


def diagnostic(c):
    result,cache,_=folders(c)
    docs=[r for r in read_json(cache/"samples.json") if r["split"]=="dev"]
    banks=Banks()
    source="auto-primary"
    path=path_for(c,source)
    banks.index["a"]=Index(path)
    with path.open("rb") as f:
        banks.mem["a"]=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    out=[]
    for key,head,label in [("a","a","auto"),("a","p","auto-with-preset-head"),
                           ("p","p","preset"),("p","a","preset-with-auto-head")]:
        scratch=cache/"head-swap.gguf"
        banks.assemble(scratch,[key]*6,key,{"output.weight":head})
        size=scratch.stat().st_size
        vals=evaluate(scratch,c,docs,label,cache/"ref")
        out.extend(dict(file_bytes=size,**r) for r in vals)
    banks.close()
    rows(result/"head-diagnostic-dev.csv",out)


if __name__=="__main__":
    diagnostic(config())
