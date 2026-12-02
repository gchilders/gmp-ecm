"""Tables for item A from tuned/compare.jsonl (tuned_compare.py).
usage: analyse_tuned.py TLEVEL_PROB tuned/compare.jsonl"""
import sys, json, re, statistics, subprocess, collections

prob_bin = sys.argv[1]
rows = [json.loads(l) for l in open(sys.argv[2])]
runs = [r for r in rows if "wall" in r]
strong = {(r["build"], r["input"], r["B1"]): r["strongest"] for r in rows if "strongest" in r}
t1meas = {("c200", 43000000): 39.64, ("c200", 850000000): 783.7}
rate = {"c200": 0.953e-6, "c300": 1.837e-6}
digits = {43000000: 50, 110000000: 55, 850000000: 65}


def S_of(r):
    m = re.match(r"Dickson\((\d+)\)", r.get("poly", "x^1"))
    return -int(m.group(1)) if m else 1


def prob(B1, B2, dF, k, S, d):
    o = subprocess.run([prob_bin], input="%.17g %.17g %g %g %d 3 %d\n" % (B1, B2, dF, k, S, d),
                       capture_output=True, text=True).stdout
    return float(o.split()[0])


g = collections.defaultdict(list)
for r in runs:
    g[(r["build"], r["input"], r["B1"], r["variant"])].append(r)


def med(key):
    rs = g.get(key, [])
    if not rs:
        return None
    w = [x["wall"] for x in rs]
    return dict(t=statistics.median(w), lo=min(w), hi=max(w), n=len(w), r=rs[0],
                rss=max(x.get("rss_MB", 0) for x in rs))


print("### Stage 2, single thread, MEASURED (median [min-max] of n runs), tuned vs untuned GMP-ECM build\n")
print("| N | B1 | variant | B2' | untuned t2 (s) | tuned t2 (s) | tuned/untuned | RSS MB (tuned) |")
print("|---|---|---|---|---|---|---|---|")
keys = sorted(set((k[1], k[2], k[3]) for k in g))
for inp, B1, v in keys:
    u, t = med(("untuned", inp, B1, v)), med(("tuned", inp, B1, v))
    if not t:
        continue
    cov = t["r"].get("B2eff") or t["r"].get("cov_hi")
    fu = "%.2f [%.2f-%.2f] n=%d" % (u["t"], u["lo"], u["hi"], u["n"]) if u else "-"
    print("| %s | %g | %s | %.4g | %s | %.2f [%.2f-%.2f] n=%d | %s | %.0f |" % (
        inp, B1, v, cov, fu, t["t"], t["lo"], t["hi"], t["n"], "%.3f" % (t["t"] / u["t"]) if u else "-", t["rss"]))

for build in ("untuned", "tuned"):
    print("\n### %s build: equal coverage and expected time per factor\n" % build)
    print("| N | B1 / digits | GMP-ECM config | B2' | S | t2 GMP | t2 EDS at B2' | EDS speed-up | E[t] GMP | E[t] EDS at same B2' | EDS/GMP |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for inp in ("c200", "c300"):
        for B1 in sorted(digits):
            d = digits[B1]
            t1 = t1meas.get((inp, B1), rate[inp] * B1)
            st = strong.get((build, inp, B1))
            for v in [x for x in ("def", st) if x]:
                m, e = med((build, inp, B1, v)), med((build, inp, B1, "eds@" + v))
                if not m or not e:
                    continue
                r = m["r"]
                S = S_of(r)
                pg = prob(B1, r["B2eff"], r["dF"], r["k"], S, d)
                pe = prob(B1, e["r"]["cov_hi"], 1, 1, 1, d)
                eg, ee = (t1 + m["t"]) / pg, (t1 + e["t"]) / pe
                print("| %s | %g / %d | %s%s | %.4g | %d | %.2f | %.2f | %.2fx | %.4g | %.4g | %.3f |" % (
                    inp, B1, d, v, " (strongest)" if v == st else "", r["B2eff"], S, m["t"], e["t"],
                    m["t"] / e["t"], eg, ee, ee / eg))
