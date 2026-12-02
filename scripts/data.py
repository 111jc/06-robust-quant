"""Build document-disjoint manifests. Publish IDs and hashes, keep source bytes local."""
import hashlib
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import polib
import pyarrow.parquet as pq

from core import DOMAINS, MODELS, folders, rows, write_json
from native import Model


def hashstr(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_wiki():
    articles = defaultdict(list)
    title = None
    for line in pq.read_table("cache/sources/wiki", columns=["text"]).column(0).to_pylist():
        line = line.strip()
        if re.fullmatch(r"= [^=].*? =", line):
            title = line[2:-2]
        elif title and line and not line.startswith("= ="):
            articles[title].append(line)
    for title, lines in articles.items():
        yield title, title, "\n".join(lines)


def read_pages():
    with zipfile.ZipFile("cache/sources/zh") as z:
        for path in sorted(z.namelist()):
            rel = path.partition("/")[2]
            if not re.fullmatch(r"library/[^/]+\.po", rel):
                continue
            entries = polib.pofile(z.read(path).decode("utf-8"))
            lines = [e.msgstr for e in entries if not e.obsolete and not e.fuzzy and re.search(r"[\u4e00-\u9fff]", e.msgstr)]
            yield rel, rel, "\n".join(lines)


def read_code():
    groups = defaultdict(list)
    with zipfile.ZipFile("cache/sources/cpython") as z:
        for path in z.namelist():
            rel = path.partition("/Lib/")[2]
            if not rel.endswith(".py") or set(rel.split("/")) & {"test", "tests", "idle_test", "testdata", "fixtures"}:
                continue
            group = rel.split("/")[0].removesuffix(".py")
            groups[group].append((rel, path))
        for group, files in sorted(groups.items()):
            for rel, path in sorted(files, key=lambda pair: hashstr("module:" + pair[0])):
                text = z.read(path).decode("utf-8-sig", errors="replace")
                if len(text) >= 1500:
                    yield group, "Lib/" + rel, text
                    break


def read_books():
    with zipfile.ZipFile("cache/sources/books") as z:
        for path in sorted(z.namelist()):
            if path.endswith(".txt"):
                yield path, path, z.read(path).decode("latin-1")


def window(model, domain, group, path, text):
    if len(text) < 750:
        return None
    key = domain + "/" + group
    code = int(hashstr("robust-quant-06-window/" + key)[:16], 16)
    # Interior section prevents sampling a copyright header for most long modules.
    left = len(text) // 10
    right = max(left, len(text) * 8 // 10 - 800)
    char_start = left + code % (right - left + 1)
    ids = model.tokens(text[char_start:char_start + 5000])
    if len(ids) < 65:
        return None
    off = (code >> 12) % (len(ids) - 64)
    tokens = ids[off:off + 65].astype("<i4")
    meta = dict(domain=domain, group=group, source_id=path, doc_sha256=hashstr(text),
                char_start=char_start, token_start=off, tokens=65,
                token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest())
    return meta, tokens.tolist()


def build(c):
    _, cache, data = folders(c)
    manifest, samples, used_hashes = [], [], set()
    with Model(MODELS / "f16.gguf", c) as model:
        for domain, generator in zip((*DOMAINS, "books"), (read_wiki, read_pages, read_code, read_books)):
            eligible = []
            for group, path, text in generator():
                row = window(model, domain, group, path, text)
                if row:
                    eligible.append(row)
            eligible.sort(key=lambda row: hashstr("rq06-split-v1/" + domain + "/" + row[0]["group"]))
            if domain == "books":
                first = 0 if c["name"] == "pilot" else 16
                splits = {"ood": (first, c["ood_books"])}
            else:
                cal = c["cal_per_domain"]
                reserve = {"wiki": 3 * cal, "zh": (3 * cal + 1) // 2, "code": cal}[domain]
                first = 0 if c["name"] == "pilot" else 32
                splits = {"test": (first, c["test_per_domain"]), "dev": (128, c["dev_per_domain"]),
                          "cal": (133, reserve)}
            for split, (start, count) in splits.items():
                chosen = eligible[start:start + count]
                if len(chosen) != count:
                    raise ValueError(f"{domain}: {len(eligible)} eligible, need {start + count}")
                for i, (meta, ids) in enumerate(chosen):
                    assert meta["token_sha256"] not in used_hashes
                    used_hashes.add(meta["token_sha256"])
                    uid = f"{domain}-{split}-{i:03d}"
                    manifest.append(dict(uid=uid, split=split, rank=i, **meta))
                    samples.append(dict(uid=uid, domain=domain, split=split, rank=i, ids=ids))
    rows(data / "manifest.csv", manifest)
    write_json(cache / "samples.json", samples)
    # Only the selected calibration inputs enter the official imatrix utility.
    calrows = [r for r in samples if r["split"] == "cal" and r["rank"] < c["cal_per_domain"]]
    with Model(MODELS / "f16.gguf", c) as model:
        pieces = [model.detokenize(r["ids"][:64]) for r in sorted(calrows, key=lambda r: (r["rank"], r["domain"]))]
        # UTF-8 windows can begin/end midway through a multibyte symbol.
        text = "\n".join(x.decode("utf-8", errors="ignore") for x in pieces)
        (cache / "imatrix-input.txt").write_bytes(text.encode("utf-8"))
        write_json(data / "imatrix-input.json", {"source_ids": [r["uid"] for r in sorted(calrows, key=lambda r:(r["rank"],r["domain"]))],
                   "original_input_tokens": len(pieces) * 64, "retokenized_without_special": len(model.tokens(text)),
                   "sha256": hashstr(text), "chunk_length": 64})
    return samples
