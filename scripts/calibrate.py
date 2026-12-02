import csv
import itertools
import time

import numpy as np

from core import BITS, DOMAINS, MODELS, folders, read_json, rows, write_json
from export import BASE, Banks
from metrics import evaluate
from native import Model

PAIRS = [(0, 1), (2, 3), (4, 5)]


def probes():
    for i, b in itertools.product(range(6), BITS):
        v = ["f"] * 6
        v[i] = b
        yield f"s{i}-{b}", v, "f"
    for i, j in PAIRS:
        v = ["f"] * 6
        v[i] = v[j] = 3
        yield f"pair{i}{j}", v, "f"
    yield "exterior", ["f"] * 6, "p"


def isolated(c):
    result, cache, _ = folders(c)
    samples = read_json(cache / "samples.json")
    use = [r for r in samples if r["split"] == "cal"]
    refs = cache / "ref"
    records = evaluate(BASE, c, use, "f16", refs)
    banks = Banks()
    scratch = cache / "probe.gguf"
    for name, plan, outer in probes():
        start = time.perf_counter()
        banks.assemble(scratch, plan, outer)
        records.extend(evaluate(scratch, c, use, name, refs))
        print(f"cal {name} {time.perf_counter() - start:.2f}s", flush=True)
    banks.close()
    rows(result / "calibration-docs.csv", records)


def hidden_outputs(path, c, samples, layer):
    hidden = []
    with Model(path, c, layer, capture_only=True) as model:
        for r in samples:
            ids = r["ids"][:-1]
            model.forward(ids)
            hidden.append(model.hidden(len(ids))[-c["score_tokens"]:])
    return np.stack(hidden).astype(np.float64)


def mean_field(c, resume=False):
    result, cache, _ = folders(c)
    samples = [r for r in read_json(cache/"samples.json")
               if r["split"] == "cal" and r["rank"] < c["cal_per_domain"]]
    banks = Banks()
    scratch = cache / "context.gguf"
    rng = np.random.default_rng(c["mc_seed"])
    records = []
    previous = {}
    snapshot = result / "mean-field-docs.csv"
    if resume and snapshot.exists():
        with snapshot.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                previous.setdefault(int(row["layer"]), []).append(row)
    for i in range(6):
        measurements = {}
        prefixes = [tuple(int(x) for x in rng.choice(BITS, size=i)) for _ in range(c["mc_draws"])]
        if i in previous and len(previous[i]) == len(samples)*len(BITS)*len(prefixes):
            for row in previous[i]:
                assert row["upstream"] == "".join(map(str, prefixes[int(row["draw"])]))
            records.extend(previous[i])
            continue
        for k,prefix in enumerate(prefixes):
            if prefix not in measurements:
                plan = list(prefix) + ["f"] * (6-i)
                banks.assemble(scratch, plan, "f")
                target = hidden_outputs(scratch, c, samples, i)
                norm = (target ** 2).sum(axis=(1,2))
                assert np.all(norm > 0)
                by_type = {}
                for b in BITS:
                    plan[i] = b
                    banks.assemble(scratch, plan, "f")
                    out = hidden_outputs(scratch, c, samples, i)
                    by_type[b] = ((out-target)**2).sum(axis=(1,2)) / norm
                measurements[prefix] = by_type
            for b, errors in measurements[prefix].items():
                for r, e in zip(samples, errors, strict=True):
                    records.append(dict(layer=i, bits=b, draw=k, upstream="".join(map(str,prefix)),
                                        uid=r["uid"], domain=r["domain"], nmse=float(e)))
        print(f"mean-field layer {i}, distinct prefixes {len(measurements)}", flush=True)
        rows(result / "mean-field-docs.csv", records)
    banks.close()
