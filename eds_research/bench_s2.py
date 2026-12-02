"""Stage-2 benchmark: GMP-ECM's stage 2 vs EDS-BGS (ecm -eds) on identical
stage-1 residues.

For each input (c200, c300: save files of one -param 3 curve) and each B2,
the save file is rebased (gpu_dev/bench/rebase_save.py) to the standard B1
whose default B2 is nearest, so that every run does stage 2 only, with
B2min = B1 and the given B2.  Variants:
  def    GMP-ECM default (its own dF, k and Brent-Suyama degree)
  p1     GMP-ECM -power 1
  bestk  GMP-ECM default S with the best -k found by a scan (single runs)
  eds    ecm -eds (automatic D)
Each timed run: /usr/bin/time -v under ulimit -v and timeout; `reps`
repetitions; medians and spread reported.  Output: JSON lines.
Usage: bench_s2.py ECM SAVEDIR OUT.jsonl input[,input] B2[,B2] reps [variants]
  env THREADS=t: OMP_NUM_THREADS for all runs (default 1)."""
import sys, os, re, subprocess, json, statistics

ECM, savedir, out = sys.argv[1], sys.argv[2], sys.argv[3]
inputs = sys.argv[4].split(",")
B2s = [float(x) for x in sys.argv[5].split(",")]
reps = int(sys.argv[6])
variants = sys.argv[7].split(",") if len(sys.argv) > 7 else ["def", "p1", "bestk", "eds"]
here = os.path.dirname(os.path.abspath(__file__))
REBASE = os.path.join(here, "..", "gpu_dev", "bench", "rebase_save.py")
B1for = {1e9: 1e6, 1e10: 3e6, 1e11: 43e6, 1e12: 110e6, 1e13: 850e6, 1e14: 2900e6, 1e15: 2900e6}
threads = os.environ.get("THREADS", "1")
MEMCAP = int(os.environ.get("MEMCAP_KB", "16000000"))


def timed(args, tlimit=7200):
    cmd = "ulimit -v %d; exec timeout %d /usr/bin/time -v %s" % (MEMCAP, tlimit, " ".join(args))
    env = dict(os.environ, OMP_NUM_THREADS=threads)
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)
    o, e = p.stdout, p.stderr
    r = {}
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)", e)
    if m:
        r["wall"] = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    u = re.search(r"User time \(seconds\): ([\d.]+)", e)
    s = re.search(r"System time \(seconds\): ([\d.]+)", e)
    if u and s:
        r["cpu"] = float(u.group(1)) + float(s.group(1))
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", e)
    if m:
        r["maxrss_MB"] = int(m.group(1)) / 1024.
    m = re.search(r"Step 2 took (\d+)ms", o)
    if m:
        r["step2_ms"] = int(m.group(1))
    r["phases"] = [l for l in o.split("\n") if re.search(r"took \d+ms|EDS: ", l)]
    m = re.search(r"dF=(\d+), k=(\d+), d=(\d+), d2=(\d+)", o)
    if m:
        r["dF"], r["k"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"polynomial ([^,]+),", o)
    if m:
        r["poly"] = m.group(1)
    m = re.search(r"EDS stage 2: D=(\d+), phi\(D\)=(\d+).*covers units in \[(-?\d+), (\d+)\]", o)
    if m:
        r["D"], r["phi"], r["cov_lo"], r["cov_hi"] = (int(m.group(i)) for i in range(1, 5))
    if p.returncode != 0 and "wall" not in r:
        r["error"] = (o + e)[-500:]
    return r


def med(rs, key):
    v = [x[key] for x in rs if key in x]
    return (statistics.median(v), min(v), max(v)) if v else None


def save_for(inp, B1):
    src = os.path.join(savedir, inp + ".save")
    dst = os.path.join(savedir, "%s_B1_%g.save" % (inp, B1))
    subprocess.run([sys.executable, REBASE, src, dst, str(int(B1))], check=True)
    return dst


fo = open(out, "a")
for inp in inputs:
    for B2 in B2s:
        B1 = B1for[B2]
        f = save_for(inp, B1)
        base = [ECM, "-v", "-resume", f, "%d" % B1, "%d" % B2]
        runs = {}
        if "bestk" in variants:
            scan = {}
            for k in (1, 2, 3, 4, 6):
                r = timed([ECM, "-v", "-k", str(k), "-resume", f, "%d" % B1, "%d" % B2])
                scan[k] = r.get("wall", 1e99)
                print(inp, B2, "k-scan", k, r.get("wall"), r.get("maxrss_MB"), r.get("dF"), flush=True)
            kbest = min(scan, key=scan.get)
        for v in variants:
            args = {"def": base, "p1": base[:2] + ["-power", "1"] + base[2:],
                    "eds": base[:2] + ["-eds"] + os.environ.get("EDS_OPTS", "").split() + base[2:]}.get(v)
            if v == "bestk":
                args = base[:2] + ["-k", str(kbest)] + base[2:]
            rs = [timed(args) for _ in range(reps)]
            rec = dict(input=inp, B1=B1, B2=B2, variant=v, threads=threads,
                       wall=med(rs, "wall"), cpu=med(rs, "cpu"),
                       maxrss_MB=med(rs, "maxrss_MB"), step2_ms=med(rs, "step2_ms"),
                       runs=rs)
            if v == "bestk":
                rec["kbest"], rec["kscan"] = kbest, scan
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(inp, B2, v, "wall", rec["wall"], "cpu", rec["cpu"], "MB", rec["maxrss_MB"], flush=True)
