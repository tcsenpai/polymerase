#!/usr/bin/env python3
"""Quality check beyond top-1: mean negative log-likelihood of the TRUE next token (teacher-forced) under CPU vs GPU logits.
If the means are close, GPU numerics do not hurt the model; top-1 flips are then near-ties. Tokens outside the top-100 are skipped (counted).
Usage: nll_compare.py NAME   (reads /tmp/logits_NAME.txt, /tmp/gpu_logits_NAME.txt, traces/prompt_ids.json, traces/workloads_meta.json)"""
import json, sys, math
name = sys.argv[1]
ids = json.load(open("traces/prompt_ids.json"))[name]["ids"]
def load(p):
    d = {}
    for line in open(p):
        t = line.split(); d[int(t[1])] = {int(a.split(":")[0]): float(a.split(":")[1]) for a in t[2:]}
    return d
c, g = load(f"/tmp/logits_{name}.txt"), load(f"/tmp/gpu_logits_{name}.txt")
nc = ng = n = miss = 0
for pos in sorted(set(c) & set(g)):
    if pos + 1 >= len(ids): continue
    t = ids[pos + 1]
    if t in c[pos] and t in g[pos]:
        nc -= c[pos][t]; ng -= g[pos][t]; n += 1
    else: miss += 1
print(f"{name:11s} n={n:5d} (skipped {miss:3d} outside top-100)  NLL cpu {nc/n:.4f}  gpu {ng/n:.4f}  delta {(ng-nc)/n:+.4f} nats/token")
