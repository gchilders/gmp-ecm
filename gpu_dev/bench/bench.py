#!/usr/bin/env python3
"""GPU-ECM performance benchmark (driver for gpu_dev/bench_suite.sh).

Estimates the time per curve of a real "ecm -gpu B1" run (default B2) for
each (input size, B1) cell from short measurements:

  stage 1: one run per size at a small B1 (B1s), stage 1 only (B2 = 0).
           Stage-1 GPU time is linear in the number of bits of the
           exponent s(B1) (checked: see PERF_LOG.md), so
             s1(B1) = [gpu_ms_per_bit * bits(B1)       (kernel)
                       + (wall - gpu)(B1s)              (startup, autotune,
                                                         transfers, ...)
                       + prep(B1)] / curves             (computing s(B1))
           with curves the default (autotuned) batch size.  bits(B1) and
           prep(B1) come from one run per B1 level, killed as soon as it
           has printed "Computing batch product".
  stage 2: a stage-1 save file at B1 = 1e4 with its B1 field rewritten to
           the cell's B1 (rebase_save.py), resumed with "-resume f B1":
           stage 1 is skipped and stage 2 runs with exactly the default B2,
           dF, k of a real run.  Stage 2 handles the curves in sub-batches
           of B = min(2^18/dF, memory fit), so it is timed for C and 2C
           curves (C = two sub-batches) and
             s2(B1) = slope + fixed / curves,
             slope = (T(2C) - T(C)) / C,  fixed = T(C) - C * slope
           (T = the "ms of GPU time" printed for Step 2, which is the
           elapsed time of the whole stage-2 loop, host work included).
Each measurement is the median of REPS runs.

Usage: bench.py LABEL  (environment: ECM, QUICK, SIZES, LEVELS, REPS,
                        S2REPS, OUT, and for comparing alternatives:
                        PARAM, EXTRA, B2)
  PARAM  parametrization of the curves (default 3, sigma 3:1000, the
         primary bench; 1, 2 or 4: sigma PARAM:1000, and stage 2 resumes a
         -param PARAM save file; 4 is the -gpu default, which tlevel.py
         --measure runs unless told otherwise)
  EXTRA  extra ecm flags for every run, e.g. "-k 4 -dickson 6"
  B2     stage-2 bound as a Python expression of b1, e.g. "100*b1"
         (default: ecm's own default B2)
  SMODE  Brent-Suyama degree S of the polynomial stage 2 when EXTRA gives
         none: "cpu" (default) passes GMP-ECM's CPU choice choose_S
         (B2 - B1) explicitly (-dickson 6/12/30 at the bench levels), which
         is what -gpu used before it got its own default, so the primary
         bench measures the same computation as before; "gpu" leaves S to
         the binary (its default; what tlevel.py --measure runs by default)
  B2MODE default B2 of the polynomial stage 2 when B2 / EXTRA give none:
         "cpu" GMP-ECM's default (GMPECM_GPU_B2=cpu for every run: the B2,
         dF, k the GPU used before it got its own B2 rule, PERF_LOG.md
         entry I), "gpu" the binary's own default (the GPU's B2 rule).
         Default: the value of SMODE, so the primary bench (SMODE cpu)
         measures the same computation as before and tlevel.py --measure
         (SMODE gpu) the -gpu defaults
The default (none of the three set, SMODE cpu) is the primary benchmark.  The
per-cell parameters that set the success probability (param, B2, dF, k,
the flags; S only for the BSGS path, tlevel.py derives the polynomial
path's as ecm does) and the GPU run's own -v "expected number of curves"
at the cell's level are recorded in the .tsv for gpu_dev/bench/tlevel.py.
"""
import contextlib, fcntl, json, math, os, re, statistics, subprocess, sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ECM = os.environ.get("ECM", os.path.join(ROOT, "ecm"))
WORK = os.path.join(HERE, "work")
OUT = os.environ.get("OUT", os.path.join(HERE, "results"))
QUICK = os.environ.get("QUICK", "0") not in ("", "0")

SIZE_W = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15,
          300: 0.20}
LEVEL_W = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}
PARAM = int(os.environ.get("PARAM", "3"))
SIGMA = "%d:1000" % PARAM
EXTRA = os.environ.get("EXTRA", "").split()
B2EXPR = os.environ.get("B2", "")
SMODE = os.environ.get("SMODE", "cpu")
if SMODE not in ("cpu", "gpu"):
    raise SystemExit("SMODE must be cpu or gpu")
B2MODE = os.environ.get("B2MODE", SMODE)
if B2MODE not in ("cpu", "gpu"):
    raise SystemExit("B2MODE must be cpu or gpu")
if B2MODE == "cpu":
    # every ecm run (subprocesses inherit it): GMP-ECM's default B2
    os.environ["GMPECM_GPU_B2"] = "cpu"
else:
    os.environ.pop("GMPECM_GPU_B2", None)
EXTRA_HAS_S = "-power" in EXTRA or "-dickson" in EXTRA
# save files of other parametrizations or flags get their own names
TAG = "" if PARAM == 3 else ".p%d" % PARAM

SIZES = [int(x) for x in os.environ.get(
    "SIZES", "155 200 300" if QUICK else "60 100 155 200 250 270 300").split()]
LEVELS = [float(x) for x in os.environ.get(
    "LEVELS", "3e6 11e6 43e6 110e6 260e6").split()]
REPS = int(os.environ.get("REPS", "3"))
S2REPS = int(os.environ.get("S2REPS", "1" if QUICK else str(REPS)))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def inp(d):
    return os.path.join(HERE, "c%d" % d)


@contextlib.contextmanager
def gpu_lock():
    """GPU_LOCK=FILE: hold flock(2) on FILE (as flock(1) does) for one ecm
    run, so that a GPU shared with other jobs is ours alone while it runs
    and they can use it in between.  Not set: no locking."""
    path = os.environ.get("GPU_LOCK")
    if not path:
        yield
        return
    with open(path, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def run(args, stdin_path=None, timeout=3600):
    with gpu_lock():
        return run_unlocked(args, stdin_path, timeout)


def run_unlocked(args, stdin_path=None, timeout=3600):
    fi = open(stdin_path) if stdin_path else subprocess.DEVNULL
    t0 = time.monotonic()
    try:
        p = subprocess.run([ECM] + args, stdin=fi, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True,
                           timeout=timeout)
    finally:
        if stdin_path:
            fi.close()
    wall = time.monotonic() - t0
    if p.returncode not in (0, 8, 2, 6, 10, 14):
        # ecm's exit codes encode "factor found" etc.; anything else is odd
        log("warning: %s exited with %d" % (args, p.returncode))
    return p.stdout, wall


def b1_str(b1):
    return "%d" % b1


def s1_small_b1(d):
    return 100000 if d <= 155 else 50000


def stats(xs):
    m = statistics.median(xs)
    spread = (max(xs) - min(xs)) / m if m > 0 and len(xs) > 1 else 0.0
    return m, spread


# ---------------------------------------------------------------- prep
def measure_prep(b1):
    """bits of s(B1) and the time to compute it (from a GPU run killed
    right after it prints the line)."""
    cmd = (["stdbuf", "-oL", ECM, "-gpu", "-v", "-sigma", SIGMA]
           + EXTRA + [b1_str(b1), "0"])
    with open(inp(60)) as fi, gpu_lock():
        p = subprocess.Popen(cmd, stdin=fi, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        bits = ms = None
        for line in p.stdout:
            m = re.search(r"Computing batch product \(of (\d+) bits\).*took "
                          r"(\d+)ms", line)
            if m:
                bits, ms = int(m.group(1)), int(m.group(2))
                break
        p.kill()
        p.wait()
    if bits is None:
        raise RuntimeError("no batch product line for B1=%g" % b1)
    return bits, ms


# ---------------------------------------------------------------- stage 1
RE_S1 = re.compile(r"Computing (\d+) Step 1 took (\d+)ms of CPU time / "
                   r"(\d+)ms of GPU time")
RE_BITS = re.compile(r"Computing batch product \(of (\d+) bits\)")
RE_SHAPE = re.compile(r"GPU: (\d+)-bit arithmetic \((TPI=\d+, L=\d+)\)|"
                      r"GPU: NTT multiplication, transform length (2\^\d+)")


def measure_s1(d):
    b1 = s1_small_b1(d)
    gpu, wall, cpu = [], [], []
    curves = bits = shape = None
    for _ in range(REPS):
        out, w = run(["-gpu", "-v", "-sigma", SIGMA] + EXTRA
                     + [b1_str(b1), "0"], inp(d))
        m = RE_S1.search(out)
        if not m:
            raise RuntimeError("no Step 1 line for c%d:\n%s" % (d, out[-2000:]))
        curves = int(m.group(1))
        cpu.append(int(m.group(2)))
        gpu.append(int(m.group(3)))
        wall.append(w * 1000)
        bits = int(RE_BITS.search(out).group(1))
        ms = RE_SHAPE.search(out)
        if ms:
            shape = ms.group(2) or ("NTT " + ms.group(3))
    g, gs = stats(gpu)
    wl, ws = stats(wall)
    over = statistics.median([w - x for w, x in zip(wall, gpu)])
    return dict(size=d, b1s=b1, bits_small=bits, curves=curves, shape=shape,
                gpu_ms=g, gpu_spread=gs, wall_ms=wl, wall_spread=ws,
                host_ms=over, cpu_ms=statistics.median(cpu),
                ms_per_bit=g / bits, runs_gpu=gpu, runs_wall=wall)


# ---------------------------------------------------------------- stage 2
RE_S2 = re.compile(r"Computing (\d+) Step 2 took (\d+)ms of CPU time / "
                   r"(\d+)ms of GPU time")
# (twisted transforms, PERF_LOG.md entry J: "primes (of order 2^.. ..), ")
RE_DF = re.compile(r"polynomial continuation, dF=(\d+), k=(\d+), (\d+) NTT "
                   r"primes(?: \([^)]*\))?, (\d+) curves at a time")
RE_B2 = re.compile(r"Using B1=\S+, B2=(\d+)")
RE_PEAK = re.compile(r"Peak memory usage: (\d+)MB")
RE_BMAX = re.compile(r"GPU stage 2: .* at most (\d+) curves")
RE_PARAM = re.compile(r"sigma=(\d):")
RE_EXP = re.compile(r"Expected number of curves to find a factor of n digits "
                    r"\(assuming one exists\):\n(.*)\n(.*)\n")
DIGITS = {3e6: 40, 11e6: 45, 43e6: 50, 110e6: 55, 260e6: 60,
          # the recommended B1 per level (README.gpu, PERF_LOG.md entry I)
          7.8e6: 40, 2.4e7: 45, 6e7: 50, 1.7e8: 55, 4.4e8: 60,
          # README.gpu's 65-digit row (B1 kept at 850e6; PERF_LOG.md K)
          8.5e8: 65}
C_DEFAULT = {3e6: 32, 11e6: 16, 43e6: 8, 110e6: 4, 260e6: 2}


def s1_save(d):
    """a stage-1 save file for c<d> at B1 = 1e4 (all the curves of one
    default batch); made once and kept in work/"""
    f = os.path.join(WORK, "c%d.b1e4%s.save" % (d, TAG))
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        tmp = f + ".tmp"
        if os.path.exists(tmp):
            os.unlink(tmp)
        run(["-gpu", "-sigma", SIGMA, "-save", tmp, "10000", "0"], inp(d))
        os.rename(tmp, f)
    return f


def s2_file(d, b1, c):
    src = s1_save(d)
    f = os.path.join(WORK, "c%d.%s.%d%s.save" % (d, b1_str(b1), c, TAG))
    if not os.path.exists(f):
        with open(src) as fi:
            lines = [next(fi) for _ in range(c)]
        sys.path.insert(0, HERE)
        import rebase_save
        with open(f, "w") as fo:
            for line in lines:
                fo.write(rebase_save.rebase(line, int(b1)))
    return f


def choose_S(b2len):
    """ecm.c choose_S (as tlevel.py)"""
    for lim, s in ((1e7, 1), (1e8, 2), (1e9, -3), (1e10, -6), (3e11, -12)):
        if b2len < lim:
            return s
    return -30


RE_POLY = re.compile(r"Using B1=\S+, B2=(\d+)(?:, polynomial (?:x\^(\d+)|"
                     r"Dickson\((\d+)\)))?")
S_FLAGS = {}


def s_flags(d, b1):
    """SMODE cpu: the CPU's choose_S as an explicit flag.  B2 does not
    depend on S, so it is read from a probe (the stage-2 run of the cell,
    killed once it prints its "Using B1=..., B2=..." line)."""
    if SMODE != "cpu" or EXTRA_HAS_S:
        return []
    if (d, b1) not in S_FLAGS:
        b2 = ([str(int(round(eval(B2EXPR, {"b1": b1}))))] if B2EXPR else [])
        cmd = (["stdbuf", "-oL", ECM, "-gpu", "-v"] + EXTRA
               + ["-resume", s2_file(d, b1, C_DEFAULT.get(b1, 4)), b1_str(b1)]
               + b2)
        B2 = None
        with gpu_lock():
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                m = RE_POLY.search(line)
                if m:
                    B2 = int(m.group(1))
                    break
            p.kill()
            p.wait()
        if B2 is None:
            raise RuntimeError("no B2 from the probe of c%d B1=%g" % (d, b1))
        S = choose_S(B2 - b1)
        S_FLAGS[(d, b1)] = (["-power", str(S)] if S > 0
                            else ["-dickson", str(-S)])
        log("c%d B1=%g: B2=%d, CPU choice of S: %s"
            % (d, b1, B2, " ".join(S_FLAGS[(d, b1)])))
    return S_FLAGS[(d, b1)]


def s2_run(d, b1, c):
    b2 = ([str(int(round(eval(B2EXPR, {"b1": b1}))))] if B2EXPR else [])
    out, w = run(["-gpu", "-v"] + EXTRA + s_flags(d, b1)
                 + ["-resume", s2_file(d, b1, c), b1_str(b1)] + b2)
    m = RE_S2.search(out)
    info = {}
    md = RE_DF.search(out)
    if md:
        info = dict(dF=int(md.group(1)), k=int(md.group(2)),
                    primes=int(md.group(3)), sub=int(md.group(4)))
    mb = RE_B2.search(out)
    if mb:
        info["B2"] = mb.group(1)
    mx = RE_BMAX.search(out)
    if mx:
        info["bmax"] = int(mx.group(1))
    mp = RE_PEAK.search(out)
    if mp:
        info["peak_mb"] = int(mp.group(1))
    mq = RE_EXP.search(out)
    if mq and b1 in DIGITS:
        # the GPU run's own -v table (tlevel.py checks its model with it)
        tab = dict(zip(mq.group(1).split(), mq.group(2).split()))
        info["exp_curves_gpu"] = tab.get(str(DIGITS[b1]), "")
    mq = RE_PARAM.search(out)
    if mq:
        info["param"] = int(mq.group(1))
    mq = RE_POLY.search(out)
    if md and mq and (mq.group(2) or mq.group(3)):
        # the S the run printed (binaries that print the polynomial stage
        # 2's own S; older ones print only an explicit -power / -dickson)
        info["S"] = int(mq.group(2)) if mq.group(2) else -int(mq.group(3))
    if md is None and re.search(r"GPU stage 2: D=(\d+)", out):
        info["S"] = 1   # BSGS: no Brent-Suyama extension
    info["path"] = ("poly" if md else
                    "bsgs" if "baby-step" in out else
                    "cpu" if "Step 2 on CPU" in out else "?")
    if "lowered" in out:
        info["note"] = "dF lowered to fit"
    if not m:
        raise RuntimeError("no Step 2 line for c%d B1=%g:\n%s"
                           % (d, b1, out[-2000:]))
    return int(m.group(3)), int(m.group(2)), w * 1000, info


def measure_s2(d, b1, batch_curves):
    c = C_DEFAULT.get(b1, 4)
    t1, cpu1, w1, info = [], [], [], {}
    for i in range(S2REPS):
        g, cp, w, info = s2_run(d, b1, c)
        if i == 0 and info.get("dF"):
            nat = max(1, (1 << 18) // info["dF"])
            if info.get("bmax", 0) * 2 > c:
                # sub-batches sized by memory (bmax = the largest):
                # C = two full sub-batches
                c = 2 * info["bmax"]
                g, cp, w, info = s2_run(d, b1, c)
            elif c < 2 * nat:   # dF lowered: make C two natural sub-batches
                c = 2 * nat
                g, cp, w, info = s2_run(d, b1, c)
        t1.append(g); cpu1.append(cp); w1.append(w)
    t2, cpu2, w2 = [], [], []
    for _ in range(S2REPS):
        g, cp, w, info2 = s2_run(d, b1, 2 * c)
        t2.append(g); cpu2.append(cp); w2.append(w)
    m1, sp1 = stats(t1)
    m2, sp2 = stats(t2)
    slope = (m2 - m1) / c
    fixed = m1 - c * slope
    per_curve = slope + max(fixed, 0) / batch_curves
    return dict(size=d, b1=b1, C=c, T1=m1, T2=m2, spread1=sp1, spread2=sp2,
                slope_ms=slope, fixed_ms=fixed, ms_per_curve=per_curve,
                cpu_ms_per_curve=(statistics.median(cpu2)
                                  - statistics.median(cpu1)) / c,
                wall_minus_gpu_ms=statistics.median(
                    [w - g for w, g in zip(w2, t2)]),
                runs1=t1, runs2=t2, **info)


# ---------------------------------------------------------------- main
def headline(cells):
    num = den = 0.0
    for c in cells:
        w = SIZE_W.get(c["size"], 0) * LEVEL_W.get(c["b1"], 0)
        num += w * math.log(c["curves_per_s"])
        den += w
    return math.exp(num / den) if den > 0 else float("nan")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    t_start = time.monotonic()
    git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                         stdout=subprocess.PIPE, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain",
                            "--untracked-files=no"],
                           stdout=subprocess.PIPE, text=True).stdout.strip()

    prep = {}
    for b1 in LEVELS:
        prep[b1] = measure_prep(b1)
        log("prep B1=%g: %d bits, %d ms" % (b1, *prep[b1]))

    s1 = {}
    for d in SIZES:
        s1[d] = measure_s1(d)
        r = s1[d]
        log("s1 c%d: %s, %d curves, %.3f us/bit/batch (spread %.1f%%), "
            "host %.0f ms" % (d, r["shape"], r["curves"], r["ms_per_bit"] * 1e3,
                              100 * r["gpu_spread"], r["host_ms"]))

    s2, cells = {}, []
    for d in SIZES:
        for b1 in LEVELS:
            r = measure_s2(d, b1, s1[d]["curves"])
            s2[(d, b1)] = r
            bits, prep_ms = prep[b1]
            a = s1[d]
            s1_batch = a["ms_per_bit"] * bits + a["host_ms"] + prep_ms
            s1c = s1_batch / a["curves"]
            s2c = r["ms_per_curve"]
            tot = s1c + s2c
            cell = dict(size=d, b1=b1, B2=r.get("B2", "?"),
                        curves=a["curves"], shape=a["shape"],
                        s1_ms=s1c, s2_ms=s2c, total_ms=tot,
                        curves_per_s=1000.0 / tot, s1_share=s1c / tot,
                        s2_share=s2c / tot, dF=r.get("dF"), k=r.get("k"),
                        sub=r.get("sub"), peak_mb=r.get("peak_mb"),
                        S=r.get("S"), param=r.get("param", PARAM),
                        exp_curves_gpu=r.get("exp_curves_gpu"),
                        flags=" ".join(EXTRA + s_flags(d, b1)
                                       + (["B2=" + B2EXPR]
                                          if B2EXPR else [])
                                       + (["B2MODE=cpu"]
                                          if B2MODE == "cpu" else [])),
                        s2_path=r["path"], s2_note=r.get("note", ""),
                        s1_kernel_ms=a["ms_per_bit"] * bits / a["curves"],
                        s1_host_ms=(a["host_ms"] + prep_ms) / a["curves"])
            cells.append(cell)
            log("cell c%d B1=%g: s1 %.2f ms s2 %.2f ms (%s dF=%s sub=%s, "
                "spread %.1f/%.1f%%) -> %.3f curves/s"
                % (d, b1, s1c, s2c, r["path"], r.get("dF"), r.get("sub"),
                   100 * r["spread1"], 100 * r["spread2"],
                   cell["curves_per_s"]))

    h = headline(cells)
    elapsed = time.monotonic() - t_start
    spreads = ([s1[d]["gpu_spread"] for d in SIZES]
               + [x for r in s2.values() for x in (r["spread1"], r["spread2"])])
    noise_max = max(spreads) if spreads else 0
    noise_med = statistics.median(spreads) if spreads else 0

    tsv = os.path.join(OUT, label + ".tsv")
    cols = ["size", "b1", "B2", "curves", "shape", "s1_ms", "s2_ms",
            "total_ms", "curves_per_s", "s1_share", "s2_share",
            "s1_kernel_ms", "s1_host_ms", "s2_path", "dF", "k", "sub",
            "peak_mb", "s2_note", "S", "param", "flags", "exp_curves_gpu"]
    with open(tsv, "w") as f:
        f.write("# label=%s git=%s%s quick=%d reps=%d s2reps=%d "
                "headline_curves_per_s=%.6f elapsed_s=%.0f noise_med=%.4f "
                "noise_max=%.4f\n" % (label, git, "+dirty" if dirty else "",
                                      QUICK, REPS, S2REPS, h, elapsed,
                                      noise_med, noise_max))
        f.write("\t".join(cols) + "\n")
        for c in cells:
            row = []
            for k in cols:
                v = c.get(k)
                if isinstance(v, float):
                    v = ("%g" % v) if k == "b1" else ("%.6g" % v)
                row.append("" if v is None else str(v))
            f.write("\t".join(row) + "\n")
    raw = dict(label=label, git=git, dirty=bool(dirty), quick=QUICK,
               reps=REPS, s2reps=S2REPS, headline=h, elapsed_s=elapsed,
               prep={b1_str(k): v for k, v in prep.items()},
               s1={str(k): v for k, v in s1.items()},
               s2={"%d/%s" % (k[0], b1_str(k[1])): v for k, v in s2.items()})
    with open(os.path.join(OUT, label + ".json"), "w") as f:
        json.dump(raw, f, indent=1)

    # human table
    print("label %s  (git %s%s, %s, %.0f s)" % (label, git,
          "+dirty" if dirty else "", "QUICK" if QUICK else "full", elapsed))
    print("%5s %7s %15s %9s %9s %9s %9s %5s %8s" % (
        "size", "B1", "B2", "s1 ms", "s2 ms", "total ms", "curves/s",
        "s2 %", "s2 dF"))
    for c in cells:
        print("%5d %7s %15s %9.2f %9.2f %9.2f %9.3f %5.0f %8s" % (
            c["size"], "%g" % c["b1"], c["B2"], c["s1_ms"], c["s2_ms"],
            c["total_ms"], c["curves_per_s"], 100 * c["s2_share"],
            "%s/%s" % (c["dF"], c["sub"])))
    print("HEADLINE weighted geometric mean curves/s: %.4f%s" % (
        h, "  (QUICK: weights renormalised over 155/200/300; not comparable "
           "with full runs)" if QUICK or set(SIZES) != set(SIZE_W) else ""))
    print("noise (max-min)/median per measurement: median %.2f%%, max %.2f%%"
          % (100 * noise_med, 100 * noise_max))
    print("results: %s (+ .json)" % tsv)


if __name__ == "__main__":
    main()
