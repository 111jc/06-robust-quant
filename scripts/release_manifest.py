"""Hash all tracked release files and verify a downloaded ZIP against both the manifest and tag."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

NAME="RELEASE-SHA256SUMS"
def sha(data):
    return hashlib.sha256(data).hexdigest()
def git(*args):
    return subprocess.check_output(["git",*args])
def manifest(data):
    pairs={}
    for line in data.decode("utf-8").splitlines():
        digest,path=line.split("  ",1)
        if path in pairs or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise ValueError(path)
        pairs[path]=digest
    return pairs
def seal():
    names=sorted(p.decode() for p in git("ls-files","-z").split(b"\0") if p and p.decode()!=NAME)
    Path(NAME).write_text("".join(f"{sha(Path(n).read_bytes())}  {n}\n" for n in names),encoding="utf-8",newline="\n")
def verify(path,revision=None):
    with zipfile.ZipFile(path) as z:
        members=[p for p in z.namelist() if not p.endswith("/")]
        roots=[p for p in members if p==NAME or p.endswith("/"+NAME)]
        if len(roots)!=1: raise ValueError("missing or ambiguous manifest")
        prefix=roots[0][:-len(NAME)]
        if len(set(members))!=len(members) or not all(p.startswith(prefix) for p in members): raise ValueError("archive layout")
        actual={p[len(prefix):]:sha(z.read(p)) for p in members}
        listed=manifest(z.read(roots[0]))
        if set(actual)!=set(listed)|{NAME}: raise ValueError("extra or missing files")
        for name,value in listed.items():
            if actual[name]!=value: raise ValueError(name)
        if revision:
            commit=git("rev-parse","--verify",revision+"^{commit}").decode().strip()
            tree=git("ls-tree","-r","-z",commit).split(b"\0")
            objects={line.split(b"\t",1)[1].decode():line.split(b"\t",1)[0].split()[-1] for line in tree if line}
            if set(objects)!=set(actual): raise ValueError("differs from tagged tree")
            ids=list(objects.values())
            batch=subprocess.run(["git","cat-file","--batch"],input=b"\n".join(ids)+b"\n",capture_output=True,check=True).stdout
            pos=0
            for (name,obj) in objects.items():
                end=batch.index(b"\n",pos); hdr=batch[pos:end].split(); size=int(hdr[2]);pos=end+1
                if obj!=hdr[0] or hdr[1]!=b"blob" or sha(batch[pos:pos+size])!=actual[name]:raise ValueError(name)
                pos+=size+1
        required=["paper/edition/paper-en.pdf","paper/edition/paper-zh.pdf","paper/edition/paper-en.tex",
                  "paper/edition/paper-zh.tex","paper/edition/references.bib","AUDIT.md","reproduce.ps1","CITATION.cff",".zenodo.json"]
        if not set(required)<=set(actual): raise ValueError("incomplete release")
        result={"archive_sha256":sha(Path(path).read_bytes()),"files":len(actual),"manifest_entries":len(listed),
                "manifest_sha256":actual[NAME],"checked_against_commit":commit if revision else None}
        print(json.dumps(result,indent=2))
        return result
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seal",action="store_true")
    ap.add_argument("--zip",type=Path)
    ap.add_argument("--commit")
    args=ap.parse_args()
    if args.seal: seal()
    if args.zip: verify(args.zip,args.commit)
