#!/usr/bin/env python3
"""b2rule_fit.py -- fit and check the GPU's default B2 rule (cudawrapper.c
gpu_rule_b2, gpu_dev/PERF_LOG.md entry I) against the t4 cost model.

The t4 study (branch "research", commit 6e08a28, directory
gpu_dev/research/t4_b1b2: model.py, bestd.py, s1cost.jsonl, s2grid*.jsonl)
measured, on this RTX 3070, the stage-1 cost per curve (linear in bits of
s(B1)) and the stage-2 cost of every achievable (dF, k) point of the
polynomial GPU stage 2 for 155/200/250/300-digit inputs (-param 4, the
GPU's S rule); p is GMP-ECM's own model (tlevel_prob.c).  For a fixed B1
and input size the best stage 2 is the measured point with the largest
p / (s1 + s2); this script fits a compact rule to those optima.

The rule (as cudawrapper.c implements it):

  T(B1, N) = T0 * (B1 / 1e7)^E * (bits(N) / 665)^G      target B2
  ladder   = the ends of K = 2 and K = 3 blocks of every power-of-2 dF
             level (bestD's B2 for "-k K" with B2min = B1), for dF up to
             CAP, the largest dF whose stage 2 fits the GPU memory; at CAP
             itself any K >= 2
  choice   = the ladder point nearest to T in log(B2)

Usage: b2rule_fit.py [--fit] [--map rec|std] [--lo B1] [--hi B1]
  default: the per-B1 table of the rule with cudawrapper.c's constants,
  against GMP-ECM's default B2 (bestD's default k); --fit: grid search of
  (T0, E, G).  Loss = E(choice) / E(best measured point for that B1 and
  size) - 1; "geo" = geometric mean over the four sizes.
  --map: the factor size p is computed for: "rec" the t4 recommended B1 per
  level (7.8e6 -> 40 digits, x2.74 per 5 digits), "std" the standard table
  (3e6 -> 40, x3 per 5 digits).
  T4=DIR the t4 directory (default: the research checkout under
  gpu_dev/bench/work/wt_research, or gpu_dev/research/t4_b1b2 here);
  TLEVEL_PROB=PATH a prebuilt tlevel_prob (else tlevel.py builds it).
"""
import math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
T4 = os.environ.get("T4")
if not T4:
    for c in (os.path.join(ROOT, "gpu_dev", "research", "t4_b1b2"),
              os.path.join(HERE, "work", "wt_research", "gpu_dev", "research",
                           "t4_b1b2"),
              "/home/harryw/gmp-ecm/gpu_dev/bench/work/wt_research/gpu_dev/"
              "research/t4_b1b2"):
        if os.path.exists(os.path.join(c, "model.py")):
            T4 = c
            break
if not T4:
    raise SystemExit("set T4 to the t4_b1b2 directory")
sys.path.insert(0, T4)
sys.path.insert(0, HERE)
import model, bestd   # noqa: E402
import tlevel         # noqa: E402

model.HELPER = os.environ.get("TLEVEL_PROB") or tlevel.helper()

# cudawrapper.c's constants (GPU_B2_T0, GPU_B2_E, GPU_B2_G)
T0, EXP, G = 3.0e10, 1.5, 0.5
SIZES = [155, 200, 250, 300]
GS = tuple(float(x) for x in os.environ.get("GS", "0 0.5 1").split())
KSET = tuple(int(x) for x in os.environ.get("KSET", "2 3").split())
BITS = {155: 515, 200: 662, 250: 830, 300: 996}   # the bench inputs (gpu_dev/bench/cNNN)


def target(b1, bits, t0=T0, e=EXP, g=G):
    return t0 * (b1 / 1e7) ** e * (bits / 665.0) ** g


def ladder(b1, cap_lev, kmax_cap=16):
    """(lev, K, B2) points: K = 2, 3 below the cap level, 2.. at it"""
    pts = []
    for lev in range(min(cap_lev, len(bestd.LPO2) - 1) + 1):
        ks = range(2, kmax_cap + 1) if lev == cap_lev else KSET
        for k in ks:
            B2 = bestd.stage2_level(lev, b1, k)
            if B2 is None or B2 <= b1:
                continue
            pts.append((lev, k, B2))
    return pts


def nearest(pts, t):
    lt = math.log(t)
    return min(pts, key=lambda p: abs(math.log(p[2]) - lt))


def rule(b1, bits, cap_lev, t0=T0, e=EXP, g=G):
    return nearest(ladder(b1, cap_lev), target(b1, bits, t0, e, g))


def digits(b1, mapping):
    if mapping == "rec":
        return int(round(40 + 5 * math.log(b1 / 7.8e6) / math.log(2.74)))
    return int(round(40 + 5 * math.log(b1 / 3e6) / math.log(3.0)))


class Cells:
    """per (B1, size): E of every measured (dF, k) point, the best, and
    the rule's ladder (the size's cap: the largest measured dF)"""

    def __init__(self, b1s, mapping):
        self.s1, self.s2 = model.S1(4), model.S2()
        self.E, self.best, self.cap, self.lad = {}, {}, {}, {}
        for size in SIZES:
            self.cap[size] = max(model.LEVEL_OF[dF] for dF in
                                 self.s2.levels(size, -3))
        for b1 in b1s:
            d = digits(b1, mapping)
            for size in SIZES:
                rows = model.evaluate(d, size, 4, self.s1, self.s2, [b1],
                                      kmax=16)
                e = {(model.LEVEL_OF[r["dF"]], r["k"]): r["E"] for r in rows}
                self.E[(b1, size)] = e
                self.best[(b1, size)] = min(e.values())
                self.lad[(b1, size)] = [(lev, k, math.log(B2)) for lev, k, B2
                                        in ladder(b1, self.cap[size])]

    def choice(self, b1, size, t0=T0, e=EXP, g=G):
        lt = math.log(target(b1, BITS[size], t0, e, g))
        lev, k, _ = min(self.lad[(b1, size)], key=lambda p: abs(p[2] - lt))
        return lev, k

    def loss(self, b1, size, point):
        x = self.E[(b1, size)].get(point)
        return None if x is None else x / self.best[(b1, size)] - 1


def grid(lo, hi, step=8):
    return [2 ** (i / step) for i in range(int(round(step * math.log2(lo))),
                                            int(round(step * math.log2(hi))) + 1)]


def geo(xs):
    return math.exp(sum(math.log1p(x) for x in xs) / len(xs)) - 1


def score(cells, b1s, t0, e, g):
    gl, worst = [], 0.0
    for b1 in b1s:
        ls = []
        for size in SIZES:
            l = cells.loss(b1, size, cells.choice(b1, size, t0, e, g))
            if l is None:
                # a dF below the measured ones (B1 near 1e6): no cost
                continue
            ls.append(l)
        if not ls:
            continue
        worst = max(worst, max(ls))
        gl.append(geo(ls))
    return sum(gl) / len(gl), max(gl), worst


def default_point(b1):
    _, _, dF, k, B2 = bestd.default(b1)
    return model.LEVEL_OF[dF], k, B2


def main():
    a = sys.argv[1:]
    mapping = a[a.index("--map") + 1] if "--map" in a else "rec"
    lo = float(a[a.index("--lo") + 1]) if "--lo" in a else 1e6
    hi = float(a[a.index("--hi") + 1]) if "--hi" in a else 1e9
    b1s = grid(lo, hi)
    cells = Cells(b1s, mapping)
    if "--fit" in a:
        res = []
        for g in GS:
            for i in range(0, 25):
                e = 1.35 + 0.0125 * i
                for j in range(0, 33):
                    t0 = 1e10 * 2 ** (j / 16)
                    s = score(cells, b1s, t0, e, g)
                    if s:
                        res.append((s, t0, e, g))
        res.sort()
        print("map %s, B1 %g .. %g: best (mean geo-loss, max geo-loss, "
              "worst cell), T0, E, G:" % (mapping, lo, hi))
        for s, t0, e, g in res[:15]:
            print("  mean %.3f%%  max %.3f%%  worst cell %.3f%%  T0 %.4g  "
                  "E %.4f  G %.2f" % (100 * s[0], 100 * s[1], 100 * s[2], t0,
                                      e, g))
        for g in GS:
            s, t0, e, _ = min(r for r in res if r[3] == g)
            print("  best with G = %.1f: mean %.3f%% max %.3f%% worst %.3f%% "
                  "(T0 %.4g E %.4f)" % (g, 100 * s[0], 100 * s[1], 100 * s[2],
                                        t0, e))
    s = score(cells, b1s, T0, EXP, G)
    print("cudawrapper.c's (T0 %.3g, E %.3g, G %.3g): mean geo-loss %.3f%%, "
          "max %.3f%%, worst cell %.3f%%" % (T0, EXP, G, 100 * s[0],
                                            100 * s[1], 100 * s[2]))
    if "--fit" in a:
        return
    print("map %s; loss %% per size 155 / 200 / 250 / 300 (cap: 2^20 at 155, "
          "2^19 above)" % mapping)
    print("| B1 | d | rule dF, k: 155 / 200 / 250 / 300 | loss | geo | "
          "default dF, k | loss | geo |")
    print("|---|---|---|---|---|---|---|---|")
    tr, td, nd = [], [], 0
    for b1 in b1s:
        pts = [cells.choice(b1, z) for z in SIZES]
        lr = [cells.loss(b1, z, p) for z, p in zip(SIZES, pts)]
        lev, kd, _ = default_point(b1)
        ld = [cells.loss(b1, z, (lev, kd)) for z in SIZES]
        tr.append(geo([x for x in lr if x is not None]))
        gd = None if None in ld else geo(ld)
        if gd is not None:
            td.append(gd)
        print("| %.3g | %d | %s | %s | %.2f | 2^%d, %d | %s | %s |" % (
            b1, digits(b1, mapping),
            " / ".join("2^%d,%d" % (bestd.level(l)[2].bit_length() - 1, k)
                       for l, k in pts),
            " / ".join("-" if x is None else "%.2f" % (100 * x) for x in lr), 100 * tr[-1],
            bestd.level(lev)[2].bit_length() - 1, kd,
            " / ".join("-" if x is None else "%.2f" % (100 * x) for x in ld),
            "-" if gd is None else "%.2f" % (100 * gd)))
    print("mean geo-loss over the grid: rule %.3f%% (max %.2f%%), default B2 "
          "%.3f%% (max %.2f%%, %d points)" % (
              100 * sum(tr) / len(tr), 100 * max(tr), 100 * sum(td) / len(td),
              100 * max(td), len(td)))
    # the t4 recommended commands: the rule's point at that B1 and its
    # modelled E relative to the recommended B2's (target digits as t4)
    rc = Cells([7.8e6, 2.4e7, 6e7, 1.7e8, 4.4e8], mapping)
    for (b1, b2), d in zip(((7.8e6, 2.34e10), (2.4e7, 9.6e10), (6e7, 5.8e11),
                            (1.7e8, 2.38e12), (4.4e8, 9.5e12)),
                           (40, 45, 50, 55, 60)):
        rec = bestd.stage2(b1, b2)
        recp = (model.LEVEL_OF[rec[2]], rec[3])
        out = []
        for z in SIZES:
            rows = model.evaluate(d, z, 4, rc.s1, rc.s2, [b1], kmax=16)
            e = {(model.LEVEL_OF[r["dF"]], r["k"]): r["E"] for r in rows}
            p = rc.choice(b1, z)
            out.append("c%d 2^%d,%d %+.2f%%" % (
                z, bestd.level(p[0])[2].bit_length() - 1, p[1],
                100 * (e[recp] / e[p] - 1)))
        print("recommended %g %g (%d digits): dF 2^%d k %d; rule (gain over "
              "the recommended B2): %s" % (b1, b2, d, rec[2].bit_length() - 1,
                                           rec[3], ", ".join(out)))


if __name__ == "__main__":
    main()
