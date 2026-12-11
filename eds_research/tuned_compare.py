"""Item A: tuned vs untuned GMP-ECM build, single thread, at B2' levels
1e11 / 1e12 / 1e13, c200 and c300 (the review's save files).

usage: tuned_compare.py ECM label out.jsonl

Per input and level (nominal B2 = 1e11 / 1e12 / 1e13 at B1 = 43e6 / 110e6 /
850e6):
  def    GMP-ECM default, 3 repeats -> B2'_def
  p1k*   -power 1 with default k, -k 1, -k 2 (one run each, B2' each), EDS
         at each of those B2' (one run each); the "strongest" GMP-ECM
         configuration is the one with the smallest t(GMP)/t(EDS at the same
         B2'), it and its EDS partner are then repeated to 3 runs
  eds    EDS at B2'_def, 3 repeats
Uses time_s2.py's run() and b2eff() (effective B2' from bestd.c's formula)."""
import sys, os, json, statistics
here = os.path.dirname(os.path.abspath(__file__))
sys.argv_saved = sys.argv
rv = os.path.join(here, "..", "r3_eds_cpu_review")
sys.path.insert(0, rv)
ECM, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
# import run/b2eff from the reviewer's script without executing its main part
src = open(os.path.join(rv, "time_s2.py")).read()
src = src[:src.index("fo = open(out")]
src = src.replace("ECM, out, inp, B1, B2, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(float(sys.argv[4])), int(float(sys.argv[5])), int(sys.argv[6])", "")
src = src.replace('variants = sys.argv[7].split(",")', "")
src = src.replace('save = os.path.join(here, "saves", "%s_%d.save" % (inp, B1))', "")
g = {"__file__": os.path.join(rv, "time_s2.py")}
exec(src, g)
run = g["run"]
fo = open(out, "a")
levels = [(43000000, 10 ** 11), (110000000, 10 ** 12), (850000000, 10 ** 13)]


def rec(inp, B1, B2, var, opts, rep):
    save = os.path.join(rv, "saves", "%s_%d.save" % (inp, B1))
    r = run([ECM, "-v"] + opts + ["-resume", save, str(B1), str(B2)])
    r.update(build=label, input=inp, B1=B1, B2run=B2, variant=var, rep=rep)
    fo.write(json.dumps(r) + "\n")
    fo.flush()
    print(label, inp, B2, var, rep, r.get("wall"), r.get("rss_MB"), r.get("B2eff") or r.get("cov_hi"),
          r.get("D"), flush=True)
    return r


for inp in ("c200", "c300"):
    for B1, B2 in levels:
        d = [rec(inp, B1, B2, "def", [], i) for i in range(3)]
        b2d = d[0]["B2eff"]
        for i in range(3):
            rec(inp, B1, b2d, "eds@def", ["-eds"], i)
        cand = {}
        for k in (None, 1, 2):
            opts = ["-power", "1"] + ([] if k is None else ["-k", str(k)])
            name = "p1" if k is None else "p1k%d" % k
            r = rec(inp, B1, B2, name, opts, 0)
            e = rec(inp, B1, r["B2eff"], "eds@" + name, ["-eds"], 0)
            cand[name] = (r["wall"] / e["wall"], opts, r["B2eff"])
        best = min(cand, key=lambda n: cand[n][0])
        for i in (1, 2):
            rec(inp, B1, B2, best, cand[best][1], i)
            rec(inp, B1, cand[best][2], "eds@" + best, ["-eds"], i)
        fo.write(json.dumps(dict(build=label, input=inp, B1=B1, B2run=B2, strongest=best,
                                 ratios={n: c[0] for n, c in cand.items()})) + "\n")
        fo.flush()
