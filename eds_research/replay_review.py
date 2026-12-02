"""Replay the reviewer's end-to-end runs (r3_eds_cpu_review/e2e_*.jsonl) with
the current binary, from exactly the Weierstrass point each run received
(ecm -param 5 -A a -x0 x -y0 y, B1 = 1, B2 given as B2min-B2), with the same
stage-2 options.  Writes records in the reviewer's format, so that
r3_eds_cpu_review/analyse_e2e.py computes the truth (PARI orders) and the
MISS/BAD counts.  4 processes; every run under ulimit -v and timeout.
Usage: replay_review.py ECM in.jsonl out.jsonl [THREADS]"""
import sys, json, re, subprocess, os
from multiprocessing import Pool

ECM, inp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
thr = sys.argv[4] if len(sys.argv) > 4 else "1"


def opts(var):
    if var.startswith("pow1"):
        return ["-power", "1"]
    m = re.match(r"D(\d+)", var)
    if m:
        return ["-edsD", m.group(1)]
    return ["-eds"]


def run(r):
    args = [ECM, "-v"] + opts(r["var"]) + ["-param", "5", "-A", r["a"], "-x0", r["x"],
                                            "-y0", r["y"], "1", "%d-%d" % (r["B2min"], r["B2"])]
    cmd = "ulimit -v 16000000; exec timeout 600 " + " ".join(args)
    p = subprocess.run(["bash", "-c", cmd], input=r["N"] + "\n", capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS=thr))
    o = p.stdout + p.stderr
    q = {k: r[k] for k in ("case", "kind", "par", "var", "B2min", "B2", "N", "ps", "qpred", "x", "y", "a")}
    q["rc"] = p.returncode
    q["found"] = [int(x) for x in re.findall(r"Factor found in step \d: (\d+)", o)]
    m = re.search(r"EDS stage 2: D=(\d+), phi\(D\)=(\d+), .*covers units in \[(-?\d+), (-?\d+)\]", o)
    if m:
        q["D"], q["phi"] = int(m.group(1)), int(m.group(2))
        q["cov"] = [int(m.group(3)), int(m.group(4))]
    if "rror" in o:
        q["errtext"] = "\n".join(l for l in o.split("\n") if "rror" in l)[:300]
    return q


recs = [json.loads(l) for l in open(inp)]
recs = [r for r in recs if "var" in r and "x" in r]
with Pool(int(os.environ.get("POOL", "4"))) as pool:
    res = pool.map(run, recs, chunksize=4)
with open(outp, "w") as fo:
    for q in res:
        fo.write(json.dumps(q) + "\n")
print("replayed", len(res))
