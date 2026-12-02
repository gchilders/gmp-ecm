"""CPU stage-2 throughput: P independent single-thread `ecm -eds -resume`
processes started together on the same residue (as a GPU stage 1 feeding the
CPU from save files would), repeated `rounds` times.  Reports per-process
wall time, aggregate curves/s and peak RSS.  Each process runs under
`ulimit -v CAP_KB` and a timeout; P * CAP_KB is kept <= 40 GB.
Usage: throughput.py ECM save B1 B2 P rounds CAP_KB out.jsonl [extra ecm options]"""
import sys, subprocess, time, json, re, os

ECM, save, B1, B2, P, rounds, cap, out = sys.argv[1:9]
extra = sys.argv[9:]
P, rounds, cap = int(P), int(rounds), int(cap)
assert P * cap <= 40000000
fo = open(out, "a")
for rd in range(rounds):
    procs = []
    t0 = time.time()
    for i in range(P):
        # process i pinned to logical CPU 2i: one per P-core (i5-12600KF:
        # CPUs 0-11 are the 6 P-cores' hyper-threads, 12-15 the E-cores)
        cmd = "ulimit -v %d; exec timeout 7200 taskset -c %d /usr/bin/time -v %s -v -eds %s -resume %s %s %s" % (
            cap, 2 * i, ECM, " ".join(extra), save, B1, B2)
        procs.append(subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, env=dict(os.environ, OMP_NUM_THREADS="1")))
    res = []
    for p in procs:
        o, e = p.communicate()
        m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (?:(\d+):)?(\d+):([\d.]+)", e)
        w = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", e)
        rss = int(m.group(1)) / 1024. if m else None
        mD = re.search(r"EDS stage 2: D=(\d+)", o)
        res.append(dict(wall=w, rss_MB=rss, D=int(mD.group(1)) if mD else None, rc=p.returncode))
    T = time.time() - t0
    rec = dict(save=os.path.basename(save), B1=B1, B2=B2, P=P, round=rd, batch_wall=T,
               curves_per_s=P / T, procs=res, extra=extra)
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    print(os.path.basename(save), B2, "P=%d" % P, "batch %.1fs" % T, "%.4f curves/s" % (P / T),
          "per-process", [r["wall"] for r in res], "RSS", [round(r["rss_MB"] or 0) for r in res], flush=True)
