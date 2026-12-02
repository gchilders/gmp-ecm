"""Comparison at equal effective coverage (after the review).

usage: analyse2.py TLEVEL_PROB file.jsonl ...   (time_s2.py format)

GMP-ECM rows: coverage = its effective B2' (bestd.c formula, from the
dF/k/d/d2/i0 line), Brent-Suyama degree as printed.  EDS rows: coverage =
top of the printed covered range, S = 1.  For each GMP-ECM configuration
the EDS stage-2 time at the same coverage is the measured eds_eq run when
one exists (coverage within 1%), else log-log interpolation between the two
nearest EDS runs (marked "interp").
Stage-1 times (for expected time per factor): c200 measured by the reviewer
(39.64 s at 43e6, 783.7 s at 850e6), otherwise B1 x the measured rate
(c200 0.953 us, c300 1.837 us per unit of B1) -- ESTIMATED."""
import sys, json, re, subprocess, collections, statistics, math

prob_bin = sys.argv[1]
rows = []
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if "wall" in r:
            rows.append(r)
rate = {"c200": 0.953e-6, "c300": 1.837e-6}
t1meas = {("c200", 43000000): 39.64, ("c200", 850000000): 783.7}
digits = {43000000: 50, 110000000: 55, 850000000: 65}


def S_of(r):
    m = re.match(r"Dickson\((\d+)\)", r.get("poly", "x^1"))
    if m:
        return -int(m.group(1))
    m = re.match(r"x\^(\d+)", r.get("poly", "x^1"))
    return int(m.group(1)) if m else 1


g = collections.defaultdict(list)
for r in rows:
    fam = "EDS" if "cov_hi" in r else "GMP"
    g[(r["input"], fam, r["variant"], r["B1"], r["B2run"])].append(r)
gmp, eds = [], collections.defaultdict(list)
for (inp, fam, v, B1, b2), rs in g.items():
    w = statistics.median(x["wall"] for x in rs)
    rss = max(x.get("rss_MB", 0) for x in rs)
    if fam == "EDS":
        eds[inp].append((rs[0]["cov_hi"], w, rss, v))
    else:
        r = rs[0]
        gmp.append(dict(inp=inp, v=v, B1=B1, b2=b2, cov=r["B2eff"], t=w, rss=rss, S=S_of(r),
                        dF=r["dF"], k=r["k"]))
for inp in eds:
    eds[inp].sort()


def eds_at(inp, cov):
    pts = eds[inp]
    for c, w, rss, v in pts:
        if abs(c / cov - 1) < 0.01:
            return w, rss, "measured"
    lo = [p for p in pts if p[0] <= cov]
    hi = [p for p in pts if p[0] >= cov]
    if not lo or not hi:
        return None, None, "out of grid"
    (c0, w0, r0, _), (c1, w1, r1, _) = lo[-1], hi[0]
    x = (math.log(cov) - math.log(c0)) / (math.log(c1) - math.log(c0))
    return math.exp(math.log(w0) + x * (math.log(w1) - math.log(w0))), max(r0, r1), "interp"


print("### Stage-2 time at equal effective coverage (single thread, MEASURED)\n")
print("| N | GMP-ECM config | B2 given | B2' covered | S | GMP-ECM t2 (s) | RSS MB | EDS t2 at B2' (s) | EDS RSS MB | EDS speed-up | EDS source |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(gmp, key=lambda r: (r["inp"], r["cov"], r["v"])):
    w, rss, src = eds_at(r["inp"], r["cov"])
    print("| %s | %s | %.3g | %.4g | %d | %.2f | %.0f | %s | %s | %s | %s |" % (
        r["inp"], r["v"], r["b2"], r["cov"], r["S"], r["t"], r["rss"],
        "%.2f" % w if w else "-", "%.0f" % rss if rss else "-", "%.2fx" % (r["t"] / w) if w else "-", src))


def prob(B1, B2, dF, k, S, d):
    o = subprocess.run([prob_bin], input="%.17g %.17g %g %g %d 3 %d\n" % (B1, B2, dF, k, S, d),
                       capture_output=True, text=True).stdout
    return float(o.split()[0])


print("\n### Expected time per factor, each family at its best measured configuration (single thread)\n")
print("| N | B1 | digits | t1 (s) | best GMP-ECM config: B2', S, t2, E[time] | best EDS: B2, t2, E[time] | EDS / GMP | EDS at GMP's B2': E[time], ratio |")
print("|---|---|---|---|---|---|---|---|")
for inp in sorted(eds):
    for B1, d in sorted(digits.items()):
        t1 = t1meas.get((inp, B1), rate[inp] * B1)
        bg = None
        for r in gmp:
            if r["inp"] != inp or r["cov"] < 10 * B1:
                continue
            e = (t1 + r["t"]) / prob(B1, r["cov"], r["dF"], r["k"], r["S"], d)
            if bg is None or e < bg[0]:
                bg = (e, r)
        be = None
        for c, w, rss, v in eds[inp]:
            if c < 10 * B1:
                continue
            e = (t1 + w) / prob(B1, c, 1, 1, 1, d)
            if be is None or e < be[0]:
                be = (e, c, w)
        if not bg or not be:
            continue
        r = bg[1]
        w, _, src = eds_at(inp, r["cov"])
        same = (t1 + w) / prob(B1, r["cov"], 1, 1, 1, d) if w else None
        edge = " (EDS optimum at grid edge)" if be[1] == max(c for c, _, _, _ in eds[inp]) else ""
        gedge = " (GMP optimum at grid edge)" if r["cov"] == max(x["cov"] for x in gmp if x["inp"] == inp) else ""
        print("| %s | %g | %d | %.1f | %s: %.3g, %d, %.1f s, %.4g%s | %.3g, %.1f s, %.4g%s | %.3f | %s |" % (
            inp, B1, d, t1, r["v"], r["cov"], r["S"], r["t"], bg[0], gedge, be[1], be[2], be[0], edge,
            be[0] / bg[0], ("%.4g, %.3f (%s)" % (same, same / bg[0], src)) if same else "-"))
