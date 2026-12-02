"""Emit Lean inputs directly from the rounded metric table and measured byte table."""
import csv
from pathlib import Path

from core import BITS, DOMAINS, config, folders, read_json


def make(c):
    r,_,_=folders(c)
    by={(int(line["layer"]),int(line["bits"]),line["domain"]):int(line["per_token_kl_nanonats"])
        for line in csv.DictReader((r/"sensitivity.csv").open(encoding="utf-8"))}
    size=read_json(r/"byte-model.json")
    plans=list(csv.DictReader((r/"plans.csv").open(encoding="utf-8")))
    selected=next(x["model"] for x in plans if x["budget"]=="primary" and x["method"]=="robust")
    tag="Measured"+c["name"].capitalize()
    lines=["import RobustQuant","",f"namespace {tag}","open RobustQuant RobustQuant.Width",
           "set_option maxHeartbeats 16000000","set_option maxRecDepth 100000","",
           "def component : Nat → Width → Nat × Nat × Nat"]
    for i in range(6):
        for b in BITS:
            val=", ".join(str(by[i,b,d]) for d in DOMAINS)
            lines.append(f"  | {i}, .q{b} => ({val})")
    lines += ["  | _, _ => (0,0,0)","","def footprint : Nat → Width → Nat"]
    for i in range(6):
        for b in BITS:
            lines.append(f"  | {i}, .q{b} => {size['per_block'][i][str(b)]}")
    lines+=["  | _, _ => 0","",
      "def accumulate : Nat → Plan → Nat × Nat × Nat",
      "  | _, [] => (0,0,0)","  | i, b :: bs =>",
      "    let a := component i b","    let v := accumulate (i+1) bs",
      "    (a.1+v.1, a.2.1+v.2.1, a.2.2+v.2.2)",
      "def loss := accumulate 0", "def blockBytes : Nat → Plan → Nat",
      "  | _, [] => 0","  | i, b :: bs => footprint i b + blockBytes (i+1) bs",
      f"def cost (p : Plan) : Nat := {size['fixed_with_header']} + blockBytes 0 p",
      f"def budget : Nat := {size['budgets']['primary']}",
      "def selected : Plan := ["+", ".join("q"+b for b in selected)+"]","",
      "theorem selected_by_enumeration : solve 6 budget cost (worst loss) = some selected := by decide",
      "theorem optimal : selected.length = 6 ∧ cost selected ≤ budget ∧",
      "    ∀ p, p.length = 6 → cost p ≤ budget → worst loss selected ≤ worst loss p :=",
      "  robust_proxy_optimal selected_by_enumeration","#print axioms selected_by_enumeration","#print axioms optimal",
      f"end {tag}",""]
    (Path("formal")/(tag+".lean")).write_text("\n".join(lines),encoding="utf-8",newline="\n")


if __name__=="__main__":
    import sys
    make(config(sys.argv[1] if len(sys.argv)>1 else "pilot"))
