#!/usr/bin/env python3
"""b2rule_compare.py [TAG] -- GMP-ECM's default B2 against the GPU's B2
rule (gpu_dev/PERF_LOG.md, entry I).

Merges the per-size results results/<TAG>_{cpu,gpu}_cNNN.tsv (made by
   SIZES=N LEVELS="3e6 11e6 43e6 110e6 260e6 7.8e6 2.4e7 6e7 1.7e8 4.4e8" \\
     tlevel.py --measure <TAG>_cpu_cN --b2mode cpu     (and --b2mode gpu)
for each size, the two back to back) into results/<TAG>_cpu.tsv and
<TAG>_gpu.tsv and prints per cell and weighted factors per hour.  Stage 1
is the same computation in both modes, so (POOL=1, the default) each cell
uses the mean of the two runs' stage-1 time; POOL=0 keeps each run's own.
"""
import math, os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = HERE
sys.path.insert(0, BENCH)
import tlevel

TAG = sys.argv[1] if len(sys.argv) > 1 else "I"
RES = os.path.join(BENCH, "results")
STD = [3e6, 11e6, 43e6, 110e6, 260e6]
REC = [7.8e6, 2.4e7, 6e7, 1.7e8, 4.4e8]


def merge(mode):
    files = sorted(glob.glob(os.path.join(RES, "%s_%s_c*.tsv" % (TAG, mode))))
    out = os.path.join(RES, "%s_%s.tsv" % (TAG, mode))
    heads, rows, cols = [], [], None
    for f in files:
        with open(f) as fi:
            heads.append(fi.readline().strip())
            cols = fi.readline()
            rows += [l for l in fi if l.strip()]
    with open(out, "w") as fo:
        fo.write("# label=%s_%s merged from %s\n" % (
            TAG, mode, " ".join(os.path.basename(f) for f in files)))
        fo.write(cols)
        fo.writelines(rows)
    return out, heads


def main():
    (fc, hc), (fg, hg) = merge("cpu"), merge("gpu")
    for h in hc + hg:
        print(h)
    _, c = tlevel.load(fc)
    _, g = tlevel.load(fg)
    tlevel.evaluate(c)
    tlevel.evaluate(g)
    keys = sorted(set(c) & set(g))
    c = {k: c[k] for k in keys}
    g = {k: g[k] for k in keys}
    # stage 1 is the same computation in both (B2 does not touch it):
    # POOL=1 gives both the mean of the two runs' stage-1 time per curve
    s1 = {}
    for path, cells in ((fc, c), (fg, g)):
        with open(path) as fi:
            fi.readline()
            cols = fi.readline().rstrip("\n").split("\t")
            for l in fi:
                r = dict(zip(cols, l.rstrip("\n").split("\t")))
                s1.setdefault((int(r["size"]), float(r["b1"])), []).append(
                    (float(r["s1_ms"]), float(r["s2_ms"]), cells))
    if os.environ.get("POOL", "1") != "0":
        for k, v in s1.items():
            m = sum(x[0] for x in v) / len(v)
            for _, s2, cells in v:
                if k in cells:
                    cl = cells[k]
                    cl["total_ms"] = m + s2
                    cl["fph"] = 3600.0 * cl["p"] / (cl["total_ms"] / 1000)
        d = sorted(abs(v[0][0] / v[1][0] - 1) for v in s1.values()
                   if len(v) == 2)
        if d:
            print("(stage 1 pooled: the mean of both runs' s1 per cell; "
                  "difference of the two s1: median %.2f%%, max %.2f%%)" % (
                      100 * d[len(d) // 2], 100 * d[-1]))
    sizes = sorted({k[0] for k in keys})
    print("| size | B1 | d | old B2 (dF, k) | new B2 (dF, k) | p new/old | "
          "t new/old | f/h old | f/h new | new/old |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for b1 in STD + REC:
        for z in sizes:
            k = (z, b1)
            if k not in c or k not in g:
                continue
            a, b = c[k], g[k]
            print("| %d | %g | %d | %.3g (2^%d, %d) | %.3g (2^%d, %d) | %.4f | "
                  "%.4f | %.4g | %.4g | %.4f |" % (
                      z, b1, tlevel.DIGITS[b1], a["B2"], int(a["dF"]).bit_length() - 1,
                      a["k"], b["B2"], int(b["dF"]).bit_length() - 1, b["k"],
                      b["p"] / a["p"], b["total_ms"] / a["total_ms"],
                      a["fph"], b["fph"], b["fph"] / a["fph"]))

    def w(cells, levels, field="fph", szs=None):
        num = den = 0.0
        for k in cells:
            if k[1] not in levels or (szs and k[0] not in szs):
                continue
            wt = tlevel.SIZE_W.get(k[0], 0) * tlevel.LEVEL_W.get(k[1], 0)
            num += wt * math.log(cells[k][field])
            den += wt
        return math.exp(num / den) if den else float("nan")

    for name, szs in (("155-300", [155, 200, 250, 300]), ("60/100", [60, 100])):
        if not any(z in sizes for z in szs):
            continue
        print("sizes %s:" % name)
        for lname, lev in (("standard B1", STD), ("recommended B1", REC)):
            a, b = w(c, lev, szs=szs), w(g, lev, szs=szs)
            print("  %s: weighted f/h old %.4f new %.4f (x%.4f)" % (
                lname, a, b, b / a))
            for b1 in lev:
                a1 = w(c, [b1], szs=szs)
                b1v = w(g, [b1], szs=szs)
                print("    B1 %g: x%.4f" % (b1, b1v / a1))
        a = w(c, STD, szs=szs)
        b = w(g, REC, szs=szs)
        print("  recommended B1 + new rule vs standard B1 + old B2: "
              "%.4f -> %.4f (x%.4f)" % (a, b, b / a))
        b2 = w(g, STD, szs=szs)
        print("  per level (rec+new over std+old):", " ".join(
            "%d: x%.4f" % (tlevel.DIGITS[s], w(g, [r], szs=szs) / w(c, [s], szs=szs))
            for s, r in zip(STD, REC)))
        print("  std B1 + new rule vs std B1 + old: x%.4f" % (b2 / a))


if __name__ == "__main__":
    main()
