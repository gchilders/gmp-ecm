"""Item F: stage-2 runs with a 40 GB address-space cap (one process at a
time), tuned build: EDS at 2e14..1e16 with -maxmem 34000 and with
-maxmem 12000 (where not measured before), and GMP-ECM's strongest
configurations without the 12 GB limit.  Each run: ulimit -v 40000000,
timeout 2400 s (40 min); a run whose plan (ECM_EDS_PLAN) predicts more than
30 min is skipped and recorded as such.
usage: f_measure.py ECM out.jsonl"""
import sys, os, re, json, subprocess
here = os.path.dirname(os.path.abspath(__file__))
ECM, out = sys.argv[1], sys.argv[2]
fo = open(out, "a")
REBASE = os.path.join(here, "..", "gpu_dev", "bench", "rebase_save.py")
work = os.environ.get("WORK", "/tmp")
CAP, TL = 40000000, 2400


def b2eff(dF, k, d1, d2, i0):
    j = k * dF
    if d2 == 1:
        i1 = i0 + j - 1
    else:
        j = j + i0 - (-(-i0 // d2))
        q, t = divmod(j, d2 - 1)
        i1 = q * d2 + t
    return (i1 - d2 + 1) * d1 + d2 - 1


def save_for(inp, B1):
    dst = os.path.join(work, "%s_%d.save" % (inp, B1))
    if not os.path.exists(dst):
        subprocess.run([sys.executable, REBASE, os.path.join(here, "bench_out", inp + ".save"), dst,
                        str(int(B1))], check=True)
    return dst


def rec(inp, B1, B2, var, opts):
    args = [ECM, "-v"] + opts + ["-resume", save_for(inp, B1), "%d" % B1] + ([] if B2 is None else ["%d" % B2])
    r = dict(build="tuned", input=inp, B1=B1, B2run=B2, variant=var, cap_kB=CAP)
    if "-eds" in opts:
        o = subprocess.run(["bash", "-c", "ECM_EDS_PLAN=1 exec timeout 60 " + " ".join(args)],
                           capture_output=True, text=True).stdout
        m = re.search(r"model ([\d.]+)s (\d+)MB", o)
        if m and float(m.group(1)) * 1.2 > 1800:
            r["skipped"] = "plan %ss x 1.2 > 30 min" % m.group(1)
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(inp, B2, var, "SKIPPED", r["skipped"], flush=True)
            return
    cmd = "ulimit -v %d; exec timeout %d /usr/bin/time -v %s" % (CAP, TL, " ".join(args))
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    o, e = p.stdout, p.stderr
    r["rc"] = p.returncode
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)", e)
    if m:
        r["wall"] = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", e)
    if m:
        r["rss_MB"] = int(m.group(1)) / 1024.
    m = re.search(r"Step 2 took (\d+)ms", o)
    if m:
        r["step2_ms"] = int(m.group(1))
    m = re.search(r"dF=(\d+), k=(\d+), d=(\d+), d2=(\d+), i0=(-?\d+)", o)
    if m:
        dF, k, d1, d2, i0 = (int(m.group(i)) for i in range(1, 6))
        r.update(dF=dF, k=k, B2eff=b2eff(dF, k, d1, d2, i0))
    m = re.search(r"polynomial ([^,]+),", o)
    if m:
        r["poly"] = m.group(1)
    m = re.search(r"EDS stage 2: D=(\d+), phi\(D\)=(\d+).*covers units in \[(-?\d+), (\d+)\]", o)
    if m:
        r.update(D=int(m.group(1)), phi=int(m.group(2)), cov_hi=int(m.group(4)))
    if "step2_ms" not in r:
        r["err"] = (o + e)[-400:]
    fo.write(json.dumps(r) + "\n")
    fo.flush()
    print(inp, B2, var, r.get("wall"), r.get("rss_MB"), r.get("D"), r.get("B2eff"), r.get("err", "")[:80], flush=True)


done12 = {("c200", 1e15), ("c200", 1e16), ("c300", 1e15), ("c300", 1e16)}   # item E (tuned)
for inp in ("c200", "c300"):
    for B2 in (2e14, 5e14, 1e15, 2e15, 5e15, 1e16):
        rec(inp, 2900e6, B2, "eds36", ["-eds", "-maxmem", "34000"])
        if (inp, B2) not in done12:
            rec(inp, 2900e6, B2, "eds12", ["-eds", "-maxmem", "12000"])
# GMP-ECM without the 12 GB cap where the cap changed its plan
for inp, B1, B2, var, opts in (
        ("c200", 850e6, 3e14, "p1M", ["-power", "1", "-maxmem", "34000"]),
        ("c200", 850e6, 1e15, "p1M", ["-power", "1", "-maxmem", "34000"]),
        ("c200", 850e6, 3e14, "defM", ["-maxmem", "34000"]),
        ("c300", 2900e6, None, "defM", ["-maxmem", "34000"]),
        ("c300", 850e6, 1e14, "p1M", ["-power", "1", "-maxmem", "34000"]),
        ("c300", 850e6, 3e14, "p1M", ["-power", "1", "-maxmem", "34000"]),
        ("c300", 850e6, 3e14, "defM", ["-maxmem", "34000"])):
    rec(inp, B1, B2, var, opts)
