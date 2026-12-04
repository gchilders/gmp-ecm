#!/usr/bin/env python3
"""edw_fph.py BENCH_OUT... -- factors per hour of an Edwards stage 1 against
the -param 2 default, from measured edw_bench.cu outputs ("RES" lines).

The model is gpu_dev/curves/breakeven.py's (table D of curves/REPORT.md):
per cell (size, B1) of bench/results/final_defaults.tsv,
    f/h ratio = p_f / p_P2 * (s1 + s2) / (s1 * cr + s2),
weighted geometric mean with the bench weights, p_f / p_P2 from
curves/results/C_targets.tsv (c from part A).  Here cr is MEASURED per
size: (edw ns/bit * bits(B1) + table build per curve) / (p2 ns/bit *
bits(B1)), with the edw kernel and w of the limb count that size runs on
(c60 L7, c100 L11, c155 L17, c200 L21, c250 L27, c270 L29, c300 L32), the
-param 2 time measured next to it (p2adj), and for an affine table the
estimated GPU batched inversion + normalisation (see EST_INV below).
bits(B1) = B1 / ln 2 (s(3e6) has 4328086 bits, 3e6 / ln 2 = 4328085)."""
import math, os, re, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LW = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}
SW = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15, 300: 0.20}
SIZE_L = {60: 7, 100: 11, 155: 17, 200: 21, 250: 27, 270: 29, 300: 32}

# GPU batched inversion (Montgomery's trick as a product tree, one host
# inversion per sub-batch), PERF_LOG S5-0: 0.56 ms per curve for 131072
# roots at 1 x 22 (4.27 ns per element, bandwidth-bound kernels), scaled by
# (L/22)^2 (conservative); plus 4 products per entry (x, y, xy, k xy) at the
# in-register product rate of the bench ("RATE").
def est_inv_ns(L, nent, ns_mul):
    return nent * (4.27 * (L / 22.0) ** 2 + 4 * ns_mul)

res = {}      # (L, a, form, w) -> dict
rate = {}     # L -> ns per product
srate = {}    # L -> ns per squaring
oprate = {}   # (L, a, form) -> (doubling ns, addition incl. T ns)
ladder = {}   # L -> (p2, p3) ns per curve-bit, medians over the session
FIX = None    # --fix EFF: addition at EFF of the in-register rate (projection)
if len(sys.argv) > 2 and sys.argv[1] == "--fix":
    FIX = float(sys.argv[2]); del sys.argv[1:3]
for fn in sys.argv[1:]:
    for l in open(fn):
        m = re.match(r"RATE L=(\d+) ns per product ([\d.]+), per squaring ([\d.]+)", l)
        if m:
            rate[int(m.group(1))] = float(m.group(2))
            srate[int(m.group(1))] = float(m.group(3))
        m = re.match(r"OPRATE L=(\d+) edw a=([-+]1) (\w+): doubling ([\d.]+) ns.*"
                     r"addition \(incl. T\) ([\d.]+) ns", l)
        if m:
            oprate[(int(m.group(1)), int(m.group(2)), m.group(3))] = (
                float(m.group(4)), float(m.group(5)))
        m = re.match(r"LADDER_ALL L=(\d+) p2 median of \d+: ([\d.]+); p3 median of \d+: ([\d.]+)", l)
        if m:
            ladder[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        if l.startswith("RES "):
            f = l.split()
            d = {f[i]: f[i + 1] for i in range(5, len(f) - 1, 2)}
            L = int(f[1][2:]); a = int(f[2][2:]); form = f[3]; w = int(f[4][2:])
            res[(L, a, form, w)] = {k: float(v) for k, v in d.items()
                                    if re.match(r"^[\d.]+$", v)}

cells = {}
with open(os.path.join(ROOT, "gpu_dev/bench/results/final_defaults.tsv")) as f:
    f.readline(); cols = f.readline().rstrip("\n").split("\t")
    for l in f:
        r = dict(zip(cols, l.rstrip("\n").split("\t")))
        cells[(int(r["size"]), float(r["b1"]))] = (float(r["s1_ms"]), float(r["s2_ms"]))
prob = {}
rows = [l.rstrip("\n").split("\t") for l in
        open(os.path.join(ROOT, "gpu_dev/curves/results/C_targets.tsv"))]
h = rows[0]
for r in rows[1:]:
    prob[r[0]] = {float(h[i].split("_")[0]): float(r[i]) for i in range(1, len(h), 2)}
prob["same"] = {b: 1.0 for b in LW}

def addm(a, form):     # products of an addition incl. the doubling's T
    return (8 if a == -1 else 9) - (form == "aff")

if FIX:
    # projection, not a measurement: the measured doubling rate, additions
    # at FIX of the in-register product rate (where measured slower)
    for k, r in res.items():
        L, a, form, w = k
        d, ad = oprate[(L, a, form)]
        ad = min(ad, addm(a, form) * rate[L] / FIX)
        r["ns/bit"] = d + r["adds/bit"] * ad

def cost_ratio(L, a, form, w, b1):
    r = res[(L, a, form, w)]
    bits = b1 / math.log(2)
    build = r["build_ns_per_curve"]
    if form == "aff":
        build += est_inv_ns(L, 1 << (w - 2), rate.get(L, 0.0))
    return (r["ns/bit"] * bits + build) / (r["p2adj"] * bits)

def best_w(L, a, form, b1):
    ws = sorted(w for (l, aa, ff, w) in res if (l, aa, ff) == (L, a, form))
    return min(ws, key=lambda w: cost_ratio(L, a, form, w, b1))

def fph(fam, a, form, wsel=None):
    num = den = 0.0
    per_level = {}
    for (s, b), (s1, s2) in cells.items():
        L = SIZE_L[s]
        if not any(k[:3] == (L, a, form) for k in res):
            return None
        w = wsel if wsel else best_w(L, a, form, b)
        if (L, a, form, w) not in res:
            return None
        cr = cost_ratio(L, a, form, w, b)
        x = prob[fam][b] * (s1 + s2) / (s1 * cr + s2)
        ww = SW[s] * LW[b]
        num += ww * math.log(x); den += ww
        per_level.setdefault(b, [0.0, 0.0])
        per_level[b][0] += SW[s] * math.log(x); per_level[b][1] += SW[s]
    return math.exp(num / den), {b: math.exp(v[0] / v[1]) for b, v in per_level.items()}

if __name__ == "__main__":
    if FIX:
        print("# PROJECTION: additions at %.0f %% of the in-register product rate\n" % (100 * FIX))
    print("## per L: ns per curve-bit (medians), kernels and rates\n")
    print("| L | curves (as -param 2) | p2 ladder | p3 ladder | p3/p2 | ns/product, /squaring (in registers) |"
          " doubling a=-1 (3M+4S) | addition+T a=-1 ext / aff | a=+1 ext / aff |")
    print("|---|---|---|---|---|---|---|---|---|")
    for L in sorted(ladder):
        p2, p3 = ladder[L]
        o = oprate
        print("| %d | | %.4f | %.4f | %.4f | %.4f, %.4f | %.4f | %.3f / %.3f | %.3f / %.3f |" % (
            L, p2, p3, p3 / p2, rate[L], srate[L], o[(L, -1, "aff")][0],
            o[(L, -1, "ext")][1], o[(L, -1, "aff")][1], o[(L, 1, "ext")][1], o[(L, 1, "aff")][1]))
    print("\n## per (L, kernel, w): ns per curve-bit, ratio vs p2 (adjacent) / vs p3\n")
    print("| L | kernel | w=6 | w=8 | w=10 | w=12 |")
    print("|---|---|---|---|---|---|")
    for L in sorted(ladder):
        for a in (-1, 1):
            for form in ("ext", "aff"):
                cells_ = []
                for w in (6, 8, 10, 12):
                    r = res.get((L, a, form, w))
                    if r is None:
                        cells_.append("-"); continue
                    x = r["ns/bit"] / r["p2adj"]
                    cells_.append("%.3f: %.3f / %.3f" % (r["ns/bit"], x,
                                  x * ladder[L][0] / ladder[L][1]))
                print("| %d | a=%+d %s | %s |" % (L, a, form, " | ".join(cells_)))
    print("\n## measured stage-1 cost ratio vs -param 2 (incl. table build), best w per B1\n")
    print("| L | a | table | " + " | ".join("B1=%g (w)" % b for b in sorted(LW)) + " |")
    print("|---|---|---|" + "---|" * len(LW))
    for L in sorted(set(k[0] for k in res)):
        for a in (-1, 1):
            for form in ("ext", "aff"):
                if (L, a, form, 6) not in res and not any(k[:3] == (L, a, form) for k in res):
                    continue
                cs = []
                for b in sorted(LW):
                    w = best_w(L, a, form, b)
                    cs.append("%.4f (%d)" % (cost_ratio(L, a, form, w, b), w))
                print("| %d | %+d | %s | %s |" % (L, a, form, " | ".join(cs)))
    print("\n## factors per hour vs -param 2 (bench weights; model of curves/REPORT.md D)\n")
    print("| family (smoothness) | kernel | f/h vs P2 | " +
          " / ".join("%g" % b for b in sorted(LW)) + " |")
    print("|---|---|---|---|")
    for fam, a in (("T6", -1), ("T2x4h", -1), ("E12", 1), ("E2x8", 1),
                   ("same", -1), ("same", 1)):
        for form in ("ext", "aff"):
            for wsel in (None, 8, 10, 12):
                o = fph(fam, a, form, wsel)
                if o is None:
                    continue
                g, pl = o
                print("| %s | a=%+d %s, %s | **%.4f** | %s |" % (
                    fam if fam != "same" else "P2's (speed only)", a, form,
                    "best w per cell" if wsel is None else "w=%d" % wsel, g,
                    " / ".join("%.3f" % pl[b] for b in sorted(pl))))
