import csv
import itertools
from collections import defaultdict

import numpy as np

from calibrate import PAIRS
from core import BITS, DOMAINS, folders, rows, write_json
from export import Banks


def objective(values, mode):
    return max(values) if mode == "robust" else sum(values)


def enumerate_best(table, domain_ids, costs, fixed, budget, mode="robust", correction=None, exact=False):
    best = None
    for plan in itertools.product(BITS, repeat=len(costs)):
        size = fixed + sum(cost[b] for cost,b in zip(costs,plan,strict=True))
        if size > budget or (exact and size != budget):
            continue
        losses = [sum(table[i,b,d] for i,b in enumerate(plan)) for d in domain_ids]
        if correction:
            for (i,j), errors in correction.items():
                if plan[i] == plan[j] == 3:
                    losses = [x + errors[d] for x,d in zip(losses,domain_ids,strict=True)]
        score = objective(losses, mode)
        if best is None or score < best[0]:
            best = (score,plan,size)
    return best


def table_for(records, counts):
    groups = defaultdict(list)
    for r in records:
        if r["domain"] in counts and int(r["rank"]) < counts[r["domain"]]:
            groups[r["model"],r["domain"]].append(float(r["kl"]))
    for (_,d),v in groups.items():
        assert len(v) == counts[d]
    # Round each measured mean once, before the discrete solve.
    avg = {k:int(np.rint(max(0., np.mean(v)) * 1e9)) for k,v in groups.items()}
    return {(i,b,d):avg[f"s{i}-{b}",d] for i in range(6) for b in BITS for d in counts}, avg


def greedy_mq(table, banks, budget, gamma):
    plan = [3] * 6
    while True:
        candidates = []
        for i, b in enumerate(plan):
            if b == 6:
                continue
            nxt = BITS[BITS.index(b)+1]
            extra = banks.cost[i][nxt] - banks.cost[i][b]
            if banks.size(plan) + extra <= budget:
                score = (table[i,b]-table[i,nxt]) / extra / (1+gamma*(b-3))
                candidates.append((-score,i,nxt))
        if not candidates:
            return tuple(plan)
        _, i, plan_b = min(candidates)
        plan[i] = plan_b


def allocate(c):
    result, cache, _ = folders(c)
    with (result/"calibration-docs.csv").open(encoding="utf-8") as f:
        docs = list(csv.DictReader(f))
    with (result/"mean-field-docs.csv").open(encoding="utf-8") as f:
        mg = defaultdict(list)
        for r in csv.DictReader(f):
            mg[int(r["layer"]), int(r["bits"])].append(float(r["nmse"]))
    mtable = {k:np.mean(v) for k,v in mg.items()}
    banks = Banks()
    budgets = banks.budgets()
    base_n = c["cal_per_domain"]
    table, av = table_for(docs, dict.fromkeys(DOMAINS, base_n))
    rows(result/"sensitivity.csv", [dict(layer=i,bits=b,domain=d,per_token_kl_nanonats=s)
                                    for (i,b,d),s in table.items()])
    records = []
    def add(method, budget, plan, family="block", ceiling=None):
        records.append(dict(method=method, budget=budget, cap=ceiling if ceiling is not None else budgets[budget],
                            model=plan if isinstance(plan,str) else "".join(map(str,plan)), family=family))
    def solve(t, ds, cap, mode="robust", interaction=None, exact=False):
        best = enumerate_best(t, ds, banks.cost, banks.fixed, cap, mode, interaction, exact)
        assert best is not None
        return best[1]
    for key,cap in budgets.items():
        add("robust",key,solve(table,DOMAINS,cap))
        add("mean",key,solve(table,DOMAINS,cap,"mean"))
        add("mixquant-adapt",key,greedy_mq(mtable,banks,cap,c["tail_gamma"]))
        for b in BITS:
            add(f"uniform-Q{b}_K",key,(b,)*6)
        add("Q4_K_M",key,"preset","native-preset")
        add("target-size",key,"auto-"+key,"native-auto")
    cap = budgets["primary"]
    for nd in [1,2,3]:
        ds = DOMAINS[:nd]
        for tag,n in [("fixed-per-domain",base_n),("fixed-total",3*base_n//nd)]:
            t,_ = table_for(docs, dict.fromkeys(ds,n))
            add(f"{tag}-{nd}","primary",solve(t, ds,cap))
    correction = {(i,j):{d:av[f"pair{i}{j}",d]-table[i,3,d]-table[j,3,d] for d in DOMAINS}
                  for i,j in PAIRS}
    add("pair-corrected","primary",solve(table,DOMAINS,cap,interaction=correction))
    slice_cap = max(banks.size(p) for p in itertools.product(BITS, repeat=6) if banks.size(p)<=cap)
    for mode in ["robust","mean"]:
        add(mode+"-exact","primary",solve(table,DOMAINS,slice_cap,mode,exact=True),ceiling=slice_cap)
    rows(result/"plans.csv",records)
    with (result/"enumeration.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model","file_bytes",*DOMAINS,"max_nanonats","sum_nanonats"])
        for p in itertools.product(BITS,repeat=6):
            losses=[sum(table[i,b,d] for i,b in enumerate(p)) for d in DOMAINS]
            w.writerow(["".join(map(str,p)),banks.size(p),*losses,max(losses),sum(losses)])
    write_json(result/"byte-model.json",{"budgets":budgets,"fixed_with_header":banks.fixed,
               "header_with_padding":banks.tpl.data,"per_block":banks.cost,"equal_slice_bytes":slice_cap})
    banks.close()
    return records
