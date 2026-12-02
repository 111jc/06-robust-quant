"""Check the block-only observation path against full forward tensor values on development inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

import numpy as np
from core import config, folders, read_json, rows
from export import BASE, PRESET
from native import Model
from metrics import log_probs, losses


def check():
    c=config()
    docs=[r for r in read_json(folders(c)[1]/"samples.json") if r["split"]=="dev" and r["rank"]==0]
    out=[]
    for path in (BASE,PRESET):
        for i in range(6):
            with Model(path,c,i,False) as full, Model(path,c,i,True) as short:
                for r in docs:
                    ids=r["ids"][:-1]
                    full.forward(ids);short.forward(ids)
                    v,w=full.hidden(len(ids)),short.hidden(len(ids))
                    assert np.array_equal(v,w)
                    logits=full.logits(len(ids))[-48:]
                    x=logits-logits.max(axis=1,keepdims=True)
                    old=(x-np.log(np.exp(x).sum(1,keepdims=True,dtype=np.float64))).astype(np.float32)
                    assert np.array_equal(old,log_probs(logits))
                    out.append(dict(file=path.name,layer=i,uid=r["uid"],values=v.size,
                                    max_abs_diff=float(abs(v-w).max()),log_probs_bitwise_equal=True))
    rows("results/capture-check.csv",out)


if __name__=="__main__":
    check()
