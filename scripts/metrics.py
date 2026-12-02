"""FP64 reductions, stable centered logits. All quantities in natural-log units."""
import numpy as np

from native import Model


def log_probs(logits):
    x = logits - logits.max(axis=1, keepdims=True)
    norm = np.log(np.exp(x).sum(axis=1, dtype=np.float64, keepdims=True))
    np.subtract(x, norm, out=x, casting="unsafe")
    return x


def losses(reference, candidate, targets):
    n = len(targets)
    pos = np.arange(n)
    p = np.exp(reference)
    np.multiply(p, reference - candidate, out=p)
    kl = np.sum(p, axis=1, dtype=np.float64)
    nll = -candidate[pos, targets].astype(np.float64)
    base = -reference[pos, targets].astype(np.float64)
    return float(kl.mean()), float(nll.mean()), float(base.mean())


def evaluate(path, c, samples, lab, refdir):
    refdir.mkdir(parents=True, exist_ok=True)
    out = []
    with Model(path, c) as model:
        for r in samples:
            ids = np.array(r["ids"], np.int32)
            model.forward(ids[:-1])
            lp = log_probs(model.logits(len(ids)-1)[-c["score_tokens"]:])
            filename = refdir / (r["uid"] + ".npy")
            if lab == "f16":
                np.save(filename, lp)
                ref = lp
            else:
                ref = np.load(filename)
            kl,nll,base = losses(ref, lp, ids[-c["score_tokens"]:])
            if not np.isfinite([kl,nll,base]).all() or kl < -1e-6:
                raise ValueError((lab, r["uid"], kl,nll,base))
            out.append(dict(model=lab, uid=r["uid"], domain=r["domain"], split=r["split"],
                            rank=r["rank"], n=c["score_tokens"], nll=nll, ref_nll=base,
                            delta_nll=nll-base, kl=kl))
    return out
