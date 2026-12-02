"""Seal or verify the small, redistributable evidence. Run after tables and the manuscript."""
import argparse
from pathlib import Path

from analyze import read
from core import digest, read_json, write_json


def split_audit():
    manifests={p:read(Path("data")/p/"manifest.csv") for p in ("pilot","confirmatory")}
    held={p:[r for r in table if r["split"] in ("test","ood")] for p,table in manifests.items()}
    a,b=({(r["domain"],r["group"]) for r in held[p]} for p in held)
    shared_hash={r["doc_sha256"] for r in held["pilot"]} & {r["doc_sha256"] for r in held["confirmatory"]}
    assert not a&b and not shared_hash
    for name,table in manifests.items():
        calibration={r["doc_sha256"] for r in table if r["split"] in ("cal","dev")}
        assert not any(r["doc_sha256"] in calibration for rows in held.values() for r in rows)
    return dict(pilot_heldout_groups=len(a),confirmatory_heldout_groups=len(b),
                shared_heldout_groups=len(a&b),shared_content_hashes=len(shared_hash))


def files():
    paths=[]
    for root in ["data","results","paper"]:
        paths.extend(p for p in Path(root).rglob("*") if p.is_file())
    paths.extend(p for p in Path("formal").glob("*") if p.is_file())
    paths.extend(Path("configs").glob("*"))
    paths.extend(Path("logs").glob("certificate-*.log"))
    paths.extend(Path(p) for p in ["PREREGISTRATION.md","protocol-addendum.md",
                 "logs/axioms.log","requirements.lock","THIRD_PARTY.md"])
    return sorted(paths,key=lambda p:p.as_posix())


def seal():
    write_json("data/split-audit.json",split_audit())
    txt="".join(f"{digest(p)}  {p.as_posix()}\n" for p in files())
    Path("SHA256SUMS").write_text(txt,encoding="utf-8",newline="\n")


def verify():
    assert read_json("data/split-audit.json")==split_audit()
    listed=set()
    for line in Path("SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha,name=line.split("  ",1)
        assert digest(name)==sha,name
        listed.add(name)
    assert listed=={p.as_posix()for p in files()}
    print(f"{len(listed)} public evidence files passed SHA-256; held-out groups and source hashes are disjoint.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["seal","verify"])
    args=parser.parse_args()
    (seal if args.action=="seal" else verify)()
