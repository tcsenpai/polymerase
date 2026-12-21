#!/usr/bin/env python3
"""Compare two q4m_run --logits outputs (teacher-forced, same token ids): top-1 agreement, logprob drift, top-10 overlap per position.
Line format: <key> <pos> <id>:<logprob> x100 (most likely first).  Usage: compare_logits.py cpu.txt gpu.txt [--tail N]"""
import sys, math


def load(p):
    d = {}
    for line in open(p):
        t = line.split()
        d[(t[0], int(t[1]))] = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in t[2:]]
    return d


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(a) & set(b))
    if not keys:
        sys.exit("no common positions")
    agree = ov10 = 0
    dl, big = [], 0
    first_diff = None
    for k in keys:
        ra, rb = a[k], b[k]
        if ra[0][0] == rb[0][0]:
            agree += 1
        elif first_diff is None:
            first_diff = k
        ov10 += len({x for x, _ in ra[:10]} & {x for x, _ in rb[:10]})
        db = dict(rb)
        lp = ra[0][1]
        if ra[0][0] in db:
            d = abs(lp - db[ra[0][0]]); dl.append(d); big += d > 0.5
    n = len(keys)
    print(f"positions {n}: top-1 agreement {agree}/{n} = {agree/n:.4f}; mean top-10 overlap {ov10/n/10:.3f}")
    if dl:
        dl.sort()
        print(f"logprob of CPU top-1 token, |cpu-gpu|: mean {sum(dl)/len(dl):.4f} median {dl[len(dl)//2]:.4f} p95 {dl[int(len(dl)*.95)]:.4f} max {dl[-1]:.3f}; >0.5 on {big}")
    if first_diff:
        print("first top-1 disagreement at", first_diff)


if __name__ == "__main__":
    main()
