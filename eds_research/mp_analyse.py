"""Tables for item D from mprime_out/bench.jsonl.
usage: mp_analyse.py TLEVEL_PROB mprime_out/bench.jsonl"""
import sys, json, subprocess

prob_bin = sys.argv[1]
R = [json.loads(l) for l in open(sys.argv[2])]
t1g = {r["n"]: r["t1"] / 1e6 for r in R if r.get("stage") == "1"}     # GMP-ECM s per unit B1
t1m = {}
for r in R:
    if r.get("prog") == "mprime" and r.get("t1"):
        t1m.setdefault(r["n"], []).append(r["t1"] / r["B1"])
t1m = {k: min(v) for k, v in t1m.items()}
lev = {10 ** 11: (43e6, 50), 10 ** 12: (110e6, 55), 10 ** 13: (850e6, 65)}


def P(B1, B2, d):
    o = subprocess.run([prob_bin], input="%.10g %.10g 1 1 1 0 %d\n" % (B1, B2, d), capture_output=True,
                       text=True).stdout
    return float(o.split()[0])


g = {}
for r in R:
    if r.get("prog") == "gmpecm" and "variant" in r:
        g[(r["n"], r["variant"], int(r["B2run"]))] = r
print("### Stage 2, single thread, MEASURED (mprime: init + stage 2 [stage 2 alone]; GMP-ECM/EDS: process wall)\n")
print("| N | B2 target | program / config | B2 covered | t2 (s) | memory (MB: own report / RSS) | EDS t2 at the same B2 (s) | EDS speed-up |")
print("|---|---|---|---|---|---|---|---|")
rows = []
for r in R:
    if r.get("prog") != "mprime":
        continue
    n, B2 = r["n"], int(r["B2"])
    e = g[(n, "eds@mprime", r["B2_actual"])] if (n, "eds@mprime", r["B2_actual"]) in g else None
    t2 = r["t2_init"] + r["t2"]
    print("| 2^%d-1 cof. | %.0e | mprime 30.19 Memory=%d (%s) | %.4g | %.2f [%.2f] | %s / %.0f | %s | %s |" % (
        n, B2, r["Memory"], r.get("stage2_desc", "").split(".")[0], r["B2_actual"], t2, r["t2"],
        r.get("mem_MB"), r["rss_MB"], "%.2f" % e["wall"] if e else "-", "%.2fx" % (t2 / e["wall"]) if e else "-"))
    rows.append(("mprime M=%d" % r["Memory"], n, B2, r["B2_actual"], t2, r["rss_MB"], t1m[n]))
for (n, v, b2), r in sorted(g.items()):
    if v.startswith("eds"):
        continue
    e = g.get((n, "eds@" + v, r["B2eff"]))
    print("| 2^%d-1 cof. | %.0e | GMP-ECM -power 1%s | %.4g | %.2f | - / %.0f | %s | %s |" % (
        n, b2, {"p1": "", "p1k1": " -k 1", "p1k2": " -k 2"}[v], r["B2eff"], r["wall"], r["rss_MB"],
        "%.2f" % e["wall"] if e else "-", "%.2fx" % (r["wall"] / e["wall"]) if e else "-"))
    rows.append(("GMP-ECM " + v, n, b2, r["B2eff"], r["wall"], r["rss_MB"], t1g[n]))
for (n, v, b2), r in sorted(g.items()):
    if v.startswith("eds"):
        rows.append(("EDS" + ("" if v == "eds" else " (" + v + ")"), n, b2 if v == "eds" else b2, r["cov_hi"],
                     r["wall"], r["rss_MB"], t1g[n]))

print("\n### Expected time per factor (stage 1 ESTIMATED = each program's measured rate at B1 = 1e6 x B1;"
      " P = ecmprob, param-0 smoothness for all three, S = 1)\n")
print("| N | B1 / digits | best mprime: B2, E[t] | best GMP-ECM (-power 1, k): B2', E[t] | best EDS: B2, E[t] | EDS/mprime | EDS/GMP-ECM |")
print("|---|---|---|---|---|---|---|")
for n in sorted(t1g):
    for B2t, (B1, d) in sorted(lev.items()):
        best = {}
        for name, nn, b2t, cov, t2, rss, rate in rows:
            if nn != n or not (B2t / 3 <= b2t <= B2t * 3 or B2t / 3 <= cov <= B2t * 3):
                continue
            fam = name.split()[0]
            E = (rate * B1 + t2) / P(B1, cov, d)
            if fam not in best or E < best[fam][0]:
                best[fam] = (E, name, cov)
        if len(best) == 3:
            print("| 2^%d-1 cof. | %.3g / %d | %.4g, %.4g s | %.4g, %.4g s | %.4g, %.4g s | %.3f | %.3f |" % (
                n, B1, d, best["mprime"][2], best["mprime"][0], best["GMP-ECM"][2], best["GMP-ECM"][0],
                best["EDS"][2], best["EDS"][0], best["EDS"][0] / best["mprime"][0],
                best["EDS"][0] / best["GMP-ECM"][0]))
print("\nstage-1 rates (us per unit of B1, MEASURED at B1 = 1e6): GMP-ECM -param 0 (base-2 repr.) %s; mprime %s" % (
    {k: round(v * 1e6, 3) for k, v in t1g.items()}, {k: round(v * 1e6, 3) for k, v in t1m.items()}))
