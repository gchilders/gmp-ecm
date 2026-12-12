#!/usr/bin/env python3
"""breakeven.py RESULTS -- per family: the probability ratio to param 2
weighted over the bench levels (smoothness alone), and the stage-1 cost
ratio (per bit, vs param 2's ladder) at which factors/hour reaches x1.05 and
x1.00 (bench weights, final_defaults.tsv split).  Uses C_targets.tsv
(c from part A)."""
import math, os, sys
RES = sys.argv[1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LW = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}
SW = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15, 300: 0.20}
cells = {}
with open(os.path.join(ROOT, "gpu_dev/bench/results/final_defaults.tsv")) as f:
    f.readline(); cols = f.readline().rstrip("\n").split("\t")
    for l in f:
        r = dict(zip(cols, l.rstrip("\n").split("\t")))
        cells[(int(r["size"]), float(r["b1"]))] = (float(r["s1_ms"]), float(r["s2_ms"]))
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(RES, "C_targets.tsv"))]
h = rows[0]
out = ["| fam | probability per curve vs P2 (level-weighted) | stage-1 cost ratio for f/h x1.05 | for x1.00 |",
       "|---|---|---|---|"]
for r in rows[1:]:
    pr = {float(h[i].split("_")[0]): float(r[i]) for i in range(1, len(h), 2)}
    g = math.exp(sum(LW[b] * math.log(pr[b]) for b in LW))
    def fph(cr):
        num = den = 0.0
        for (s, b), (s1, s2) in cells.items():
            w = SW[s] * LW[b]
            num += w * math.log(pr[b] * (s1 + s2) / (s1 * cr + s2)); den += w
        return math.exp(num / den)
    def solve(t):
        lo, hi = 0.3, 2.0
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if fph(m) > t else (lo, m)
        return m
    out.append("| %s | %.4f | %.4f | %.4f |" % (r[0], g, solve(1.05), solve(1.0)))
open(os.path.join(RES, "D_breakeven.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
