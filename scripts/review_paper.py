"""Check both XeLaTeX editions, their shared claims and embedded fonts (requires pypdf)."""
import collections
import hashlib
import json
import re
from pathlib import Path
from pypdf import PdfReader

ED=Path("paper/edition")
def argument(s,i):
    while i<len(s) and s[i].isspace():
        i+=1
    assert s[i]=="{"
    level=1;start=i+1
    for j in range(start,len(s)):
        if s[j]=="{" and s[j-1]!="\\":level+=1
        if s[j]=="}" and s[j-1]!="\\":level-=1
        if not level:return s[start:j],j+1
    raise ValueError("unclosed TeX group")
def numbers(s):
    return collections.Counter(re.findall(r'(?<![0-9])[+-]?[0-9]+(?:[,.][0-9]+)*',s.replace("{,}",",")))
def main():
    checked=0
    for filename in ("body.tex","quality-float.tex","results-body.tex","tables.tex"):
        s=(ED/filename).read_text(encoding="utf-8")
        for m in re.finditer(r'\\D\{',s):
            a,j=argument(s,m.end()-1);b,_=argument(s,j)
            if numbers(a)!=numbers(b):
                raise ValueError((filename,a,b,numbers(a)-numbers(b),numbers(b)-numbers(a)))
            checked+=1
    info={}
    for lang in ("en","zh"):
        path=ED/f"paper-{lang}.pdf"
        p=PdfReader(path);fonts={};texts=[]
        def scan(resources):
            if not resources:return
            res=resources.get_object()
            for ref in res.get("/Font",{}).get_object().values() if "/Font" in res else []:
                f=ref.get_object()
                base=str(f.get("/BaseFont","unknown"))
                if "/DescendantFonts" in f: f=f["/DescendantFonts"][0].get_object()
                desc=f.get("/FontDescriptor")
                embedded=bool(desc and any(k in desc.get_object() for k in ("/FontFile","/FontFile2","/FontFile3")))
                fonts[base]=embedded
            for ref in res.get("/XObject",{}).get_object().values() if "/XObject" in res else []:
                obj=ref.get_object()
                if obj.get("/Subtype")=="/Form" and obj.get("/Resources"):scan(obj["/Resources"])
        for page in p.pages:
            scan(page["/Resources"])
            texts.append(page.extract_text() or "")
            assert list(page.mediabox)[2:]==[612,792]
        txt="\n".join(texts)
        assert "??" not in txt and "0.4408" in txt and "444446" in txt and "0.3377" in txt
        assert fonts and all(fonts.values()),fonts
        if lang=="zh": assert any("SimSun" in x or "Fandol" in x for x in fonts)
        info[lang]={"pages":len(texts),"text_chars_per_page":list(map(len,texts)),"embedded_fonts":sorted(fonts),
                    "pdf_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    print(json.dumps({"bilingual_fragments_checked":checked,"editions":info},indent=2,ensure_ascii=False))
if __name__=="__main__": main()
