#!/usr/bin/env python3
"""compare.py OLD.tsv NEW.tsv -- per-cell and headline speedup (new/old,
in curves per second: > 1 means NEW is faster) of two bench_suite results.
Only cells present in both are compared; the headline is recomputed over
them with the suite's weights."""
import math, sys

SIZE_W = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15,
          300: 0.20}
LEVEL_W = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}


def load(p):
    with open(p) as f:
        head = f.readline().strip()
        cols = f.readline().rstrip("\n").split("\t")
        rows = {}
        for line in f:
            r = dict(zip(cols, line.rstrip("\n").split("\t")))
            rows[(int(r["size"]), float(r["b1"]))] = r
    return head, rows


def hl(rows, keys, field="curves_per_s"):
    num = den = 0.0
    for k in keys:
        w = SIZE_W.get(k[0], 0) * LEVEL_W.get(k[1], 0)
        num += w * math.log(float(rows[k][field]))
        den += w
    return math.exp(num / den)


def main():
    ho, a = load(sys.argv[1])
    hn, b = load(sys.argv[2])
    print("old:", ho)
    print("new:", hn)
    keys = sorted(set(a) & set(b))
    print("%5s %7s | %9s %9s %6s | %9s %9s %6s | %9s %9s %6s" % (
        "size", "B1", "s1 old", "s1 new", "x", "s2 old", "s2 new", "x",
        "c/s old", "c/s new", "x"))
    for k in keys:
        o, n = a[k], b[k]
        f = lambda r, c: float(r[c])
        print("%5d %7s | %9.2f %9.2f %6.3f | %9.2f %9.2f %6.3f | %9.3f %9.3f "
              "%6.3f" % (k[0], "%g" % k[1],
                         f(o, "s1_ms"), f(n, "s1_ms"),
                         f(o, "s1_ms") / f(n, "s1_ms"),
                         f(o, "s2_ms"), f(n, "s2_ms"),
                         f(o, "s2_ms") / f(n, "s2_ms"),
                         f(o, "curves_per_s"), f(n, "curves_per_s"),
                         f(n, "curves_per_s") / f(o, "curves_per_s")))
    ha, hb = hl(a, keys), hl(b, keys)
    print("HEADLINE over %d common cells: %.4f -> %.4f curves/s, speedup "
          "%.4fx (%+.2f%%)" % (len(keys), ha, hb, hb / ha,
                              100 * (hb / ha - 1)))


if __name__ == "__main__":
    main()
