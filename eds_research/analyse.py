"""Tables for results.md from bench_s2.py output (JSON lines).

  analyse.py TLEVEL_PROB stage1.json file.jsonl [file.jsonl ...]

stage1.json: {"c200": seconds_per_B1_unit, "c300": ...} (stage-1 time per
unit of B1 for -param 3, measured; stage-1 time is ESTIMATED as rate * B1).
TLEVEL_PROB: eds_research/tlevel_prob.c compiled (GMP-ECM's ecmprob).
Expected time per factor = (t_stage1 + t_stage2) / P(curve finds a factor of
the target size), P from GMP-ECM's own model with the Brent-Suyama degree
actually used (default: GMP-ECM's Dickson degree; -power 1 and -eds: 1)."""
import sys, json, subprocess, re, collections

prob_bin, s1file = sys.argv[1], sys.argv[2]
rate = json.load(open(s1file))
recs = []
for f in sys.argv[3:]:
    recs += [json.loads(l) for l in open(f) if l.strip()]
digits_for = {1e6: 35, 3e6: 40, 43e6: 50, 110e6: 55, 850e6: 65, 2900e6: 70}
PARAM = 3


def S_of(r):
    poly = None
    for run in r["runs"]:
        poly = run.get("poly", poly)
    if r["variant"] in ("p1", "eds") or poly is None:
        return 1
    m = re.match(r"Dickson\((\d+)\)", poly)
    if m:
        return -int(m.group(1))
    m = re.match(r"x\^(\d+)", poly)
    return int(m.group(1)) if m else 1


def dFk(r):
    for run in r["runs"]:
        if "dF" in run:
            return run["dF"], run["k"]
    return 1, 1


def prob(B1, B2, dF, k, S, d):
    out = subprocess.run([prob_bin], input="%g %g %g %g %d %d %d\n" % (B1, B2, dF, k, S, PARAM, d),
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


tab = collections.defaultdict(dict)
for r in recs:
    key = (r["input"], r["B2"], r.get("threads", "1"))
    tab[key][r["variant"]] = r

names = {"def": "GMP-ECM default", "p1": "GMP-ECM -power 1", "bestk": "GMP-ECM best -k",
         "eds": "EDS-BGS (-eds)"}
for thr in sorted(set(k[2] for k in tab)):
    print("\n### Stage 2 alone, %s thread(s): wall s median [min-max] / CPU s / peak RSS MB\n" % thr)
    print("| input | B1 | B2 | variant | params | wall (s) | CPU (s) | RSS (MB) | EDS speed-up |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key in sorted(k for k in tab if k[2] == thr):
        row = tab[key]
        eds = row.get("eds")
        for v in ("def", "p1", "bestk", "eds"):
            if v not in row:
                continue
            r = row[v]
            w, c, m = r["wall"], r["cpu"], r["maxrss_MB"]
            if v == "eds":
                run = r["runs"][0]
                par = "D=%s phi=%s" % (run.get("D"), run.get("phi"))
            else:
                dF, k = dFk(r)
                par = "dF=%d k=%d S=%d" % (dF, k, S_of(r))
            sp = ("%.2fx" % (w[0] / eds["wall"][0])) if eds and v != "eds" else ""
            print("| %s | %g | %g | %s | %s | %.2f [%.2f-%.2f] | %.2f | %.0f | %s |"
                  % (key[0], r["B1"], key[1], names[v], par, w[0], w[1], w[2], c[0], m[0], sp))
    print("\n### Expected time per factor (stage 1 ESTIMATED from the measured rate, stage 2 MEASURED), %s thread(s)\n" % thr)
    print("| input | B1 | B2 | digits | t1 (s) | variant | t2 (s) | P(curve) | E[time]/factor (s) | vs default |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(k for k in tab if k[2] == thr):
        row = tab[key]
        B1 = row[next(iter(row))]["B1"]
        d = digits_for[B1]
        t1 = rate[key[0]] * B1
        dF, k = dFk(row.get("def", row[next(iter(row))]))
        base = None
        for v in ("def", "p1", "bestk", "eds"):
            if v not in row:
                continue
            r = row[v]
            S = S_of(r)
            p = prob(B1, key[1], dF, k, S, d)
            t2 = r["wall"][0]
            et = (t1 + t2) / p
            if v == "def":
                base = et
            print("| %s | %g | %g | %d | %.1f | %s | %.2f | %.3g | %.4g | %s |"
                  % (key[0], B1, key[1], d, t1, names[v], t2, p, et,
                     ("%.3f" % (et / base)) if base else ""))

# Each variant with its own best B2 for a given B1: stage-2 times hardly
# depend on B1 (only B2min = B1 moves), so the measured (B2, t2) grid is
# reused for every standard B1; E[time] minimised over the grid (B2 >= 10 B1).
print("\n### Expected time per factor, each variant at its best B2 of the measured grid (1 thread)\n")
print("| input | B1 | digits | t1 (s) | default: best B2 | E (s) | -power 1: best B2 | E (s) | EDS: best B2 | E (s) | EDS / default |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for inp in sorted(set(k[0] for k in tab)):
    grid = collections.defaultdict(dict)
    for key, row in tab.items():
        if key[0] == inp and key[2] == "1":
            for v, r in row.items():
                grid[v][key[1]] = r
    for B1, d in sorted(digits_for.items()):
        t1 = rate[inp] * B1
        best = {}
        for v in ("def", "p1", "eds"):
            cand = []
            for B2, r in grid[v].items():
                if B2 < 10 * B1:
                    continue
                dF, k = dFk(grid["def"].get(B2, r))
                p = prob(B1, B2, dF, k, S_of(r), d)
                cand.append(((t1 + r["wall"][0]) / p, B2))
            if cand:
                best[v] = min(cand)
        if "def" in best and "eds" in best and "p1" in best:
            print("| %s | %g | %d | %.1f | %g | %.4g | %g | %.4g | %g | %.4g | %.3f |"
                  % (inp, B1, d, t1, best["def"][1], best["def"][0], best["p1"][1], best["p1"][0],
                     best["eds"][1], best["eds"][0], best["eds"][0] / best["def"][0]))
