"""Item E, second batch (grid extension where the fit extrapolated): B2 = 1e7
for all three families, GMP-ECM -power 1 -maxmem 12000 at 3e14 and 1e15 (c200).
Item E measurements on the tuned build (single thread, one run each):
stage-2 time versus B2 for GMP-ECM -power 1 (default k), GMP-ECM default at
the standard (B1, default B2) pairs, and EDS from 1e8 to 1e16; plus stage-1
time at B1 = 1e6 and 3e6 (-param 3).  Records in time_s2.py format (+ build,
B1, B2run, variant).  Items A's runs (1.4e11 .. 2.6e13) complete the grid.
usage: e_measure.py ECM out.jsonl"""
import sys, os, json, subprocess, re, time
here = os.path.dirname(os.path.abspath(__file__))
rv = os.path.join(here, "..", "r3_eds_cpu_review")
ECM, out = sys.argv[1], sys.argv[2]
src = open(os.path.join(rv, "time_s2.py")).read()
src = src[:src.index("fo = open(out")]
for a in ("ECM, out, inp, B1, B2, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(float(sys.argv[4])), int(float(sys.argv[5])), int(sys.argv[6])",
          'variants = sys.argv[7].split(",")', 'save = os.path.join(here, "saves", "%s_%d.save" % (inp, B1))'):
    src = src.replace(a, "")
g = {"__file__": os.path.join(rv, "time_s2.py")}
exec(src, g)
run = g["run"]
fo = open(out, "a")
REBASE = os.path.join(here, "..", "gpu_dev", "bench", "rebase_save.py")
work = os.environ.get("WORK", "/tmp")


def save_for(inp, B1):
    src = os.path.join(here, "bench_out", inp + ".save")
    dst = os.path.join(work, "%s_%d.save" % (inp, B1))
    if not os.path.exists(dst):
        subprocess.run([sys.executable, REBASE, src, dst, str(int(B1))], check=True)
    return dst


def rec(inp, B1, B2, var, opts):
    args = [ECM, "-v"] + opts + ["-resume", save_for(inp, B1), "%d" % B1] + ([] if B2 is None else ["%d" % B2])
    r = run(args, tl=7000)
    r.update(build="tuned", input=inp, B1=B1, B2run=B2, variant=var)
    fo.write(json.dumps(r) + "\n")
    fo.flush()
    print(inp, B1, B2, var, r.get("wall"), r.get("rss_MB"), r.get("B2eff") or r.get("cov_hi"), r.get("D"), flush=True)


for inp in ("c200", "c300"):
    rec(inp, 1e5, 1e7, "p1", ["-power", "1"])
    rec(inp, 1e5, 1e7, "def", [])
    rec(inp, 1e5, 1e7, "eds", ["-eds"])
rec("c200", 850e6, 3e14, "p1mm", ["-power", "1", "-maxmem", "12000"])
rec("c200", 850e6, 1e15, "p1mm", ["-power", "1", "-maxmem", "12000"])
