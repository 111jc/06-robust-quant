"""Before holdout access: sign, shift invariance, group isolation, budget and optimizer edge cases."""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np

from allocate import enumerate_best
from core import BITS, MODELS, config, digest, folders, read_json, write_json
from export import Banks
from metrics import log_probs, losses


def check(c):
    r,cache,_=folders(c)
    x=np.array([[1000.,999.,995.],[-1000.,-1001.,-1005.]],dtype=np.float32)
    y=log_probs(x)
    z=log_probs(x[:,::-1].copy())
    assert np.array_equal(y[0],y[1])
    assert losses(y,y,np.array([0,1]))[0] == 0.
    assert losses(y,z,np.array([0,1]))[0] > 0
    assert losses(y,z,np.array([0,0]))[1] > losses(y,z,np.array([0,0]))[2]
    costs = [{3:1,4:1,6:3}]
    t = {(0,b,d):v for b,vs in [(3,(0,8,0)),(4,(4,4,4)),(6,(0,0,0))] for d,v in enumerate(vs)}
    avg=enumerate_best(t,range(3),costs,0,1,"mean")
    worst=enumerate_best(t,range(3),costs,0,1)
    assert avg[1]==(3,) and worst[1]==(4,) and enumerate_best(t,range(3),costs,0,0) is None
    assert enumerate_best(t,range(3),costs,0,3)[1]==(6,)
    assert enumerate_best(t,[],costs,0,0,mode="mean") is None
    tied={k:1 for k in t}
    assert enumerate_best(tied,range(3),costs,0,2)[1]==(3,)
    assert enumerate_best(tied,range(3),costs,0,2,exact=True) is None
    samples=read_json(cache/"samples.json")
    assert len({r["uid"] for r in samples})==len(samples)
    assert len({tuple(r["ids"]) for r in samples})==len(samples)
    assert all(len(r["ids"])==65 for r in samples)
    import csv
    manifest=list(csv.DictReader((folders(c)[2]/"manifest.csv").open(encoding="utf-8")))
    assert len({(r["domain"],r["group"]) for r in manifest})==len(manifest)
    for meta, s in zip(manifest,samples,strict=True):
        assert meta["uid"]==s["uid"] and hashlib.sha256(np.asarray(s["ids"],dtype="<i4").tobytes()).hexdigest()==meta["token_sha256"]
    banks=Banks()
    plan=(3,4,6,6,4,3)
    native=cache/"native-check.gguf"
    banks.native_plan(plan,native,c["name"]+"-check")
    stitched=cache/"assembled-check.gguf"
    banks.assemble(stitched,plan,"p")
    assert digest(native)==digest(stitched)
    banks.close()
    write_json(r/"checks.json",{"synthetic_mean_winner":avg,"synthetic_robust_winner":worst,
       "negative_log_likelihood_and_forward_kl":"passed","ties_infeasible_exact_boundary":"passed",
       "native_and_assembled_mixed_sha256":digest(native),"input_manifest_rows_verified":len(samples)})


if __name__=="__main__":
    check(config(sys.argv[1] if len(sys.argv)>1 else "pilot"))
