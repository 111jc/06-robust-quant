"""Independent replay in a disposable release checkout with a fresh Python environment."""
import csv
import math
from pathlib import Path

from core import config, digest, folders, read_json, write_json
from data import build
from calibrate import isolated, mean_field
from allocate import allocate
from experiment import export_freeze, path_for
from metrics import evaluate


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    c=config("confirmatory")
    result, cache, data=folders(c)
    locked=["plans.csv","sensitivity.csv","enumeration.csv","byte-model.json"]
    expected={n:digest(result/n) for n in locked}
    expected_models={r["model"]:r["sha256"] for r in records(result/"models.csv")}
    expected_nll={(r["model"],r["uid"]):r for r in records(result/"test-docs.csv")}
    report={"manifest_matches":{}}
    for profile in ["pilot","confirmatory"]:
        p=config(profile)
        manifest=folders(p)[2]/"manifest.csv"
        old=digest(manifest)
        build(p)
        report["manifest_matches"][profile]=digest(manifest)==old
        assert report["manifest_matches"][profile]
    isolated(c)
    mean_field(c)
    allocate(c)
    report["plan_tables_exact"]={n:digest(result/n)==v for n,v in expected.items()}
    export_freeze(c)
    actual_models={r["model"]:r["sha256"] for r in records(result/"models.csv")}
    report["model_hash_matches"]={k:actual_models[k]==v for k,v in expected_models.items()}
    docs=[r for r in read_json(cache/"samples.json") if r["split"] in ("test","ood")]
    report["forward_checks"]={}
    for label in ["f16","444446","444464","preset","auto-primary","334443","333444","334446","444444"]:
        out=evaluate(path_for(c,label),c,docs,label,cache/"review-ref")
        errors={k:max(abs(float(expected_nll[label,r["uid"]][k])-r[k]) for r in out)
                for k in ("nll","delta_nll","kl")}
        report["forward_checks"][label]={"documents":len(out),"maximum_absolute_error":errors}
        print("replayed",label,errors,flush=True)
    write_json(cache/"review-rerun.json",report)
    assert all(report["plan_tables_exact"].values())
    assert all(report["model_hash_matches"].values())
    assert max(max(v["maximum_absolute_error"].values()) for v in report["forward_checks"].values())<1e-6


if __name__=="__main__":
    main()
