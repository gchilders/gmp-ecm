# Stage-2 selector data (phase 3): EDS-BGS against the polynomial GPU stage
# 2, -param 4, each at its own default B2, over N size and B1.
#
# Per bits: the stage-1 time per curve at a small B1 at the default curve
# count (full occupancy), scaled linearly in B1 (checked: A100 1000 bits
# 12.99 ms at 3e6, 47.59 at 11e6).  Per (B1, path):
#   probe   real B1, default B2, 32 curves, killed after the header: the
#           path's B2, dF, k, Brent-Suyama polynomial and its table of
#           expected curves per factor size
#   batch   B1 1000 with stage 2 on [B1, B2] (the argument "B1-B2", so
#           the range and dF are the probe's) at the default curve count,
#           killed once the stage-2 plan prints: curves per batch
#   timed   the same (and -k for poly), one or two whole batches: stage-2
#           ms per curve.  Stage-2 cost does not depend on the residues.
#           (With B2min 1000 instead of B1, poly's range no longer fit the
#           probe's k blocks of dF and took twice the dF.)
# Expected time per factor of d digits = curves(d) * (S1(B1) + S2).
# usage: s2_selector_grid.py ECM OUTDIR BITS "B1 ..."  (numbers: lines
# "bits b n" in ~/data/edsgpu/p6_bench_nums.txt; env EDS_B2X, REUSE below)
import os, re, subprocess, sys, time
ECM, OUT, BITS, B1S = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split()
nums = {}
for l in open(os.path.expanduser("~/data/edsgpu/p6_bench_nums.txt")):
    b, _, n = l.split(); nums[int(b)] = n
N = nums[BITS] + "\n"
# EDS_B2X: EDS at this multiple of its default B2 (its table from a probe
# at that B2).  REUSE: a finished grid directory; the stage-1 rate and the
# poly results are read from it instead of measured again.
B2X = float(os.environ.get("EDS_B2X", "1"))
REUSE = os.environ.get("REUSE")
os.makedirs(OUT, exist_ok=True)
TARGET = {1e6: 35, 3e6: 40, 11e6: 45, 43e6: 50, 110e6: 55, 260e6: 60}

def run(args, log, timeout=None):
    t = time.time()
    try:
        r = subprocess.run(args, input=N, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=timeout)
        out, rc = r.stdout, r.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        rc = "timeout"
    open(log, "w").write(out)
    return rc, out, time.time() - t

def run_until(args, pattern, log, timeout):
    """Run ECM until a line matching PATTERN (a regex) has printed, then
    kill it (it would go on to a long stage 1 or stage 2), or until
    TIMEOUT seconds.  Returns the output so far."""
    import select, signal
    pr = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    pr.stdin.write(N); pr.stdin.close()
    out, t0 = "", time.time()
    while time.time() - t0 < timeout:
        r, _, _ = select.select([pr.stdout], [], [], 1.0)
        if r:
            line = pr.stdout.readline()
            if line == "": break
            out += line
            if re.search(pattern, out):
                break                 # (the table pattern spans its lines)
    if pr.poll() is None:
        pr.send_signal(signal.SIGINT); time.sleep(2)
        if pr.poll() is None: pr.kill()
        pr.wait()
    open(log, "w").write(out)
    return out

def curves_table(out):
    m = re.search(r"Expected number of curves to find a factor of n digits[^\n]*\n(.*)\n(.*)\n", out)
    if not m: return {}
    return {int(d): float(v) for d, v in zip(m.group(1).split(), m.group(2).split())
            if re.match(r"^[\d.e+]+$", v)}

def s_ms(out):
    m = re.search(r"Computing (\d+) Step 1 took \d+ms of CPU time / (\d+)ms of GPU", out)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)

def s2_ms(out):
    m = re.search(r"Computing (\d+) Step 2 \(EDS-BGS\) on the GPU took (\d+)ms", out)
    if m: return int(m.group(1)), int(m.group(2)), "eds"
    m = re.search(r"Computing (\d+) Step 2 took \d+ms of CPU time / (\d+)ms of GPU", out)
    if m and "polynomial continuation" in out: return int(m.group(1)), int(m.group(2)), "poly"
    return None, None, None

# stage 1: B1 3e5 up to 1000 bits, 1e5 above (minutes at full occupancy)
b1s = 3e5 if BITS <= 1000 else 1e5
if REUSE:
    rc, out = "reused", open(os.path.join(REUSE, "%d_s1.out" % BITS)).read()
else:
    rc, out, _ = run([ECM, "-gpu", "-v", "-param", "4", "-sigma", "4:1000", "%g" % b1s, "0"],
                     os.path.join(OUT, "%d_s1.out" % BITS))
nc, ms = s_ms(out)
if nc is None:
    print("%d: stage 1 failed rc %s" % (BITS, rc)); sys.exit(1)
s1rate = ms / nc / b1s          # ms per curve per unit of B1
print("%d bits: S1 %.4g ms/curve at B1 %g (%d curves) -> %.4g ms per 1e6" %
      (BITS, ms / nc, b1s, nc, s1rate * 1e6)); sys.stdout.flush()

for B1 in B1S:
    b1 = float(B1); tag = "%d_%s" % (BITS, B1)
    res = {}
    for path, flag in (("eds", "-eds"), ("poly", "-noeds")):
        pre = os.path.join(OUT, "%s_%s" % (tag, path))
        if REUSE and path == "poly":
            rp = os.path.join(REUSE, "%s_poly" % tag)
            try:
                pout, tout = open(rp + "_probe.out").read(), open(rp + "_timed.out").read()
            except OSError:
                print("%s poly: nothing to reuse" % tag); continue
            m = re.search(r"Using B1=[\d-]+, B2=([\d-]+)", pout)
            c2, ms2, how = s2_ms(tout)
            if not m or c2 is None:
                print("%s poly: nothing to reuse" % tag); continue
            res[path] = dict(B2=int(m.group(1)), s2=ms2 / c2, tab=curves_table(pout))
            print("%s poly (reused): B2 %.3g S2 %.2f ms/curve" % (tag, res[path]["B2"], ms2 / c2))
            continue
        rc = "-"
        out = run_until([ECM, "-gpu", "-v", "-param", "4", "-gpucurves", "32",
                         "-sigma", "4:1000", flag, B1],
                        r"Expected number of curves[^\n]*\n[^\n]*\n[^\n]*\n", pre + "_probe.out", 60)
        m = re.search(r"Using B1=[\d-]+, B2=(\d+)(, polynomial ([^,]+))?", out)
        mk = re.search(r"dF=(\d+), k=(\d+)", out)
        tab = curves_table(out)
        if not m or not tab:
            print("%s %s: probe failed (%s)" % (tag, path, rc)); continue
        B2, poly = m.group(1), m.group(3) or "-"
        if path == "eds" and B2X != 1:
            B2 = str(int(int(B2) * B2X))
            out = run_until([ECM, "-gpu", "-v", "-param", "4", "-gpucurves", "32",
                             "-sigma", "4:1000", flag, B1, B2],
                            r"Expected number of curves[^\n]*\n[^\n]*\n[^\n]*\n", pre + "_probeX.out", 60)
            tab = curves_table(out)
        dF, k = mk.group(1), mk.group(2)
        extra = ["-k", k] if path == "poly" else []
        rng = "%d-%s" % (int(b1), B2)     # stage 2 on [B1, B2], as the probe
        # curves per batch at the default curve count
        out = run_until([ECM, "-gpu", "-v", "-param", "4", "-sigma", "4:1000", flag]
                        + extra + ["1000", rng],
                        r"curves per batch|curves at a time|not fit|on the CPU|rror",
                        pre + "_batch.out", 300)
        mb = re.search(r"(\d+) curves per batch", out) if path == "eds" else \
             re.search(r"(\d+) curves at a time", out)
        if not mb:
            why = "does not fit" if "not fit" in out or "on the CPU" in out else "no plan line"
            print("%s %s: B2 %s, no GPU batch (%s, rc %s)" % (tag, path, B2, why, rc)); continue
        nb = 2 if b1 <= 11e6 else 1
        C = int(mb.group(1)) * nb
        rc, out, wall = run([ECM, "-gpu", "-v", "-param", "4", "-gpucurves", str(C),
                             "-sigma", "4:1000", flag] + extra + ["1000", rng],
                            pre + "_timed.out", timeout=3600)
        c2, ms2, how = s2_ms(out)
        mk2 = re.search(r"dF=(\d+), k=(\d+)", out)
        if c2 is None or how != path:
            print("%s %s: timed run gave no %s stage 2 (rc %s)" % (tag, path, path, rc)); continue
        s2 = ms2 / c2
        note = "" if path == "eds" or (mk2 and mk2.group(1) == dF) else " (dF %s != probe %s)" % (mk2.group(1) if mk2 else "?", dF)
        res[path] = dict(B2=int(B2), s2=s2, tab=tab)
        print("%s %s: B2 %.3g %s dF %s k %s, batch %s, %d curves, S2 %.2f ms/curve%s" %
              (tag, path, int(B2), poly, dF, k, mb.group(1), c2, s2, note)); sys.stdout.flush()
    s1 = s1rate * b1
    if len(res) == 2:
        e, p = res["eds"], res["poly"]
        ds = [d for d in (35, 40, 45, 50, 55, 60, 65) if d in e["tab"] and d in p["tab"]]
        r = {d: e["tab"][d] * (s1 + e["s2"]) / (p["tab"][d] * (s1 + p["s2"])) for d in ds}
        t = TARGET.get(b1)
        print("%s RATIO eds/poly expected time: %s | at target p%s: %s | S1 %.1f ms, S2 eds %.1f poly %.1f" %
              (tag, " ".join("%d:%.2f" % (d, r[d]) for d in ds), t,
               "%.2f" % r[t] if t in r else "-", s1, e["s2"], p["s2"])); sys.stdout.flush()
