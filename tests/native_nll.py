"""Compare teacher-forced logits scoring with llama.cpp's own perplexity executable."""
import math
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

import numpy as np
from core import BIN, config, folders, rows, run_logged
from export import BASE, PRESET
from metrics import log_probs
from native import Model


def check():
    c=config(); _,cache,_=folders(c)
    text=(cache/"imatrix-input.txt").read_text(encoding="utf-8")
    measurements=[]
    for label,path in [("f16",BASE),("preset",PRESET)]:
        log=Path("logs")/("native-ppl-"+label+".log")
        run_logged([BIN/"llama-perplexity.exe","-m",path,"-f",cache/"imatrix-input.txt",
                   "-ngl","0","-c","64","-b","64","-ub","64","-t","4","-tb","4","--chunks","2"],log)
        matches=re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)",log.read_text(errors="replace"))
        if not matches:
            raise ValueError(str(log))
        official=float(matches[-1]); scores=[]
        with Model(path,c) as m:
            ids=m.tokens(text)
            for chunk in np.split(ids[:128],2):
                m.forward(chunk)
                lp=log_probs(m.logits(64)[32:63])
                scores.extend(-lp[np.arange(31),chunk[33:64]].astype(float))
        ours=sum(scores)/len(scores)
        error=abs(ours-math.log(official))
        assert error < 2e-4,(label,ours,official,error)
        measurements.append(dict(model=label,scored_tokens=len(scores),bridge_nll=ours,native_cli_ppl=official,
                              native_log_ppl=math.log(official),absolute_difference=error))
    rows("results/native-ppl-check.csv",measurements)


if __name__=="__main__":
    check()
