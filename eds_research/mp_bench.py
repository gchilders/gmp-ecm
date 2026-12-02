"""Item D: Prime95/mprime v30.19 as a second ECM stage-2 baseline.

usage: mp_bench.py out.jsonl

Numbers: N1 = (2^683 - 1)/1367 (203 digits), N2 = (2^1013 - 1)/6079 (302
digits), both composite, from mprime_run/pick.gp.
mprime runs from mprime_run/ (offline: prime.txt UsePrimenet=0, work in
worktodo.txt, -d), one curve, B1 = 1e6, B2 = 1e11 / 1e12 / 1e13, once with
Memory=12000 (MB) and once with Memory = EDS's measured RSS at that B2;
stage-1 and stage-2 times from its own log lines.
GMP-ECM (same tuned build, base-2 representation chosen automatically):
-param 0 stage 1 to B1 = 1e6 (saved; its time = stage-1 rate), then
-power 1 with default k, -k 1, -k 2 and EDS, at the same nominal B2 and EDS
also at mprime's actual B2 and at GMP-ECM's B2'.
Every run under ulimit -v 16000000 and a timeout; one process at a time."""
import sys, os, re, json, subprocess, time
here = os.path.dirname(os.path.abspath(__file__))
mpdir = os.path.join(here, "mprime_run")
ECM = os.path.join(here, "..", "ecm")
out = sys.argv[1]
fo = open(out, "a")
nums = {"N683": (683, 1367), "N1013": (1013, 6079)}
rv = os.path.join(here, "..", "r3_eds_cpu_review")
src = open(os.path.join(rv, "time_s2.py")).read()
src = src[:src.index("fo = open(out")]
for a in ("ECM, out, inp, B1, B2, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(float(sys.argv[4])), int(float(sys.argv[5])), int(sys.argv[6])",
          'variants = sys.argv[7].split(",")', 'save = os.path.join(here, "saves", "%s_%d.save" % (inp, B1))'):
    src = src.replace(a, "")
g = {"__file__": os.path.join(rv, "time_s2.py")}
exec(src, g)
run = g["run"]


def emit(d):
    fo.write(json.dumps(d) + "\n")
    fo.flush()
    print({k: v for k, v in d.items() if k not in ("log",)}, flush=True)


def mprime(n, c, fac, B1, B2, mem):
    pt = open(os.path.join(mpdir, "prime.txt")).read()
    pt = re.sub(r"Memory=\d+", "Memory=%d" % mem, pt)
    open(os.path.join(mpdir, "prime.txt"), "w").write(pt)
    open(os.path.join(mpdir, "worktodo.txt"), "w").write('ECM2=1,2,%d,-1,%d,%d,1,"%d"\n' % (n, B1, B2, fac))
    for f in ("results.txt", "results.json.txt", "mprime.pid"):
        p = os.path.join(mpdir, f)
        if os.path.exists(p):
            os.remove(p)
    t0 = time.time()
    p = subprocess.run(["bash", "-c", "cd %s && ulimit -v 16000000; exec timeout 7200 /usr/bin/time -v ./mprime -d < /dev/null" % mpdir],
                       capture_output=True, text=True)
    o = p.stdout
    r = dict(prog="mprime", n=n, B1=B1, B2=B2, Memory=mem, rc=p.returncode, wall_total=time.time() - t0)
    m = re.search(r"Stage 1 complete\..*Total time: ([\d.]+) sec", o)
    r["t1"] = float(m.group(1)) if m else None
    m = re.search(r"Stage 2 init complete\..*Time: ([\d.]+) sec", o)
    r["t2_init"] = float(m.group(1)) if m else 0.0
    m = re.search(r"Stage 2 complete\..*Total time: ([\d.]+) sec", o)
    r["t2"] = float(m.group(1)) if m else None
    m = re.search(r"Stage 2 GCD complete\. Time: ([\d.]+) sec", o)
    r["t2_gcd"] = float(m.group(1)) if m else 0.0
    m = re.search(r"Actual B2 will be (\d+)", o)
    r["B2_actual"] = int(m.group(1)) if m else B2
    m = re.search(r"Using (\d+)MB of memory\.\s*(.*)", o)
    if m:
        r["mem_MB"], r["stage2_desc"] = int(m.group(1)), m.group(2).strip()
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", p.stderr)
    r["rss_MB"] = int(m.group(1)) / 1024. if m else None
    m = re.search(r"Edwards curve #1 with s=(\d+)", o)
    r["sigma"] = m.group(1) if m else None
    r["log"] = [l for l in o.split("\n") if re.search(r"Stage|B2|memory|D:|FFT|pair|poly|Edwards", l)]
    emit(r)
    return r


def ecm_N(n, fac):
    return (2 ** n - 1) // fac


for name, (n, fac) in nums.items():
    N = ecm_N(n, fac)
    save = os.path.join(mpdir, "%s.save" % name)
    if os.path.exists(save):
        os.remove(save)
    inp = os.path.join(mpdir, "%s.n" % name)
    open(inp, "w").write("%d\n" % N)
    cmd = "ulimit -v 16000000; exec timeout 3000 %s -v -param 0 -sigma 0:12345 -save %s 1000000 0 < %s" % (ECM, save, inp)
    o = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
    m = re.search(r"Step 1 took (\d+)ms", o)
    emit(dict(prog="gmpecm", n=n, stage="1", B1=1e6, t1=int(m.group(1)) / 1000.0,
              repr=[l for l in o.split("\n") if l.startswith("Using") and "B1" not in l]))
    for B2 in (10 ** 11, 10 ** 12, 10 ** 13):
        rs = {}
        for name2, opts in (("p1", ["-power", "1"]), ("p1k1", ["-power", "1", "-k", "1"]),
                            ("p1k2", ["-power", "1", "-k", "2"]), ("eds", ["-eds"])):
            r = run([ECM, "-v"] + opts + ["-resume", save, "1000000", str(B2)], tl=7000)
            r.update(prog="gmpecm", n=n, variant=name2, B2run=B2)
            emit(r)
            rs[name2] = r
        for name2 in ("p1", "p1k1", "p1k2"):
            b2e = rs[name2]["B2eff"]
            r = run([ECM, "-v", "-eds", "-resume", save, "1000000", str(b2e)], tl=7000)
            r.update(prog="gmpecm", n=n, variant="eds@" + name2, B2run=b2e)
            emit(r)
        eds_rss = int(rs["eds"]["rss_MB"]) + 1
        m12 = mprime(n, -1, fac, 1000000, B2, 12000)
        r = run([ECM, "-v", "-eds", "-resume", save, "1000000", str(m12["B2_actual"])], tl=7000)
        r.update(prog="gmpecm", n=n, variant="eds@mprime", B2run=m12["B2_actual"])
        emit(r)
        mprime(n, -1, fac, 1000000, B2, max(64, eds_rss))
