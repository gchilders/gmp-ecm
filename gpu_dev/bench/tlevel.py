#!/usr/bin/env python3
"""tlevel.py -- expected time per factor ("factors per hour"), the secondary
GPU-ECM benchmark metric, from bench.py results.

For each bench cell (input size, B1) the target is a factor of the digits
that B1 is the usual level for (B1 = 3e6/11e6/43e6/110e6/260e6 -> 40/45/50/
55/60 digits).  The success probability p of one curve is GMP-ECM's own
model, exactly what "ecm -v" prints as "Expected number of curves" (1/p):
ecmprob (B1, B2, 10^(digits-0.5)/c, dF^2 k, S), c the parametrization's
smoothness correction (print_expcurves, ecm.c; via tlevel_prob.c linked
with .libs/libecm.a; for -param 4 the value 1.268 measured in
gpu_dev/curves/REPORT.md), with the param, B2, dF, k and Brent-Suyama S that the
GPU run used (recorded per cell by bench.py).  With t the measured seconds
per curve (stage 1 + stage 2) of the cell:

  expected curves     = 1 / p
  expected time       = t / p              (seconds per factor found)
  factors per hour    = 3600 p / t

The metric is the weighted geometric mean of factors per hour over the
cells, with the weights of the headline (bench.py SIZE_W x LEVEL_W).  Unlike
the curves/s headline it is fair to changes of param, B2, dF, k or S.

Usage:
  tlevel.py A.tsv [B.tsv ...]      per cell and weighted, each file; with
                                   several, ratios to the first over the
                                   common cells
  tlevel.py --measure LABEL [--param P] [--extra "FLAGS"] [--b2 EXPR]
            [--smode cpu|gpu] [--b2mode cpu|gpu]
                                   run bench.py (results/LABEL.tsv) with
                                   these overrides (PARAM, EXTRA, B2, SMODE,
                                   B2MODE of bench.py; QUICK, SIZES, LEVELS,
                                   REPS, S2REPS, GPU_LOCK pass through), then
                                   evaluate it.  Without --param / --smode
                                   (or PARAM / SMODE in the environment) it
                                   measures the -gpu defaults: -param 4,
                                   the GPU's own S and the GPU's own B2
                                   rule (PARAM=4 SMODE=gpu, B2MODE follows
                                   SMODE).  The defaults before: --b2mode
                                   cpu (GMP-ECM's default B2, entry I);
                                   --param 2 --b2mode cpu; the primary
                                   bench's computation (-param 3, the CPU's
                                   S and B2): --param 3 --smode cpu
                                   Cells of the recommended B1 values
                                   (LEVELS="7.8e6 2.4e7 6e7 1.7e8 4.4e8")
                                   get the target digits and weights of
                                   their level (40 .. 60 digits)
  tlevel.py --validate [SIZE:B1:PARAM ...]
                                   check the model against the "Expected
                                   number of curves" table that a CPU
                                   "ecm -v" run prints (killed after it)

S: the .tsv's S column if set (BSGS: 1; the polynomial stage 2's S as the
run printed it, for binaries that print it), else from the recorded flags
(-power n: n, -dickson n: -n), else GMP-ECM's default choose_S (B2 - B1)
(ecm.c), which is what the GPU's polynomial stage 2 used by default before
it got its own default S.  Old .tsv files
without a param column are param 3.  Where the .tsv has the GPU run's own
printed expected curves (exp_curves_gpu), the model is checked against it.
"""
import math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ECM = os.environ.get("ECM", os.path.join(ROOT, "ecm"))
WORK = os.path.join(HERE, "work")
HELPER = os.path.join(WORK, "tlevel_prob")

SIZE_W = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15,
          300: 0.20}
LEVEL_W = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}
DIGITS = {3e6: 40, 11e6: 45, 43e6: 50, 110e6: 55, 260e6: 60}
# the recommended B1 per level for this GPU path (README.gpu, PERF_LOG.md
# entry I): the same target digits, the weight of their level
REC_B1 = {7.8e6: 3e6, 2.4e7: 11e6, 6e7: 43e6, 1.7e8: 110e6, 4.4e8: 260e6}
for _b1, _std in REC_B1.items():
    LEVEL_W[_b1] = LEVEL_W[_std]
    DIGITS[_b1] = DIGITS[_std]
# README.gpu's 65-digit row (B1 850e6; PERF_LOG.md entry K), outside the
# weighted sets: the weight of 260e6
LEVEL_W[8.5e8] = 0.1
DIGITS[8.5e8] = 65


def choose_S(b2len):
    """ecm.c choose_S"""
    for lim, s in ((1e7, 1), (1e8, 2), (1e9, -3), (1e10, -6), (3e11, -12)):
        if b2len < lim:
            return s
    return -30


def flag_S(flags):
    a = flags.split()
    for i, x in enumerate(a[:-1]):
        if x == "-power":
            return int(a[i + 1])
        if x == "-dickson":
            return -int(a[i + 1])
    return None


def helper():
    src = os.path.join(HERE, "tlevel_prob.c")
    lib = os.path.join(ROOT, ".libs", "libecm.a")
    if (not os.path.exists(HELPER)
            or os.path.getmtime(HELPER) < max(os.path.getmtime(src),
                                               os.path.getmtime(lib))):
        os.makedirs(WORK, exist_ok=True)
        subprocess.check_call(["cc", "-O2", "-o", HELPER, src, lib,
                               "-L/usr/local/lib", "-lgmp", "-lm"])
    return HELPER


def probs(queries):
    """queries: (B1, B2, dF, k, S, param, digits) -> list of p"""
    if not queries:
        return []
    inp = "".join("%r %r %r %r %d %d %d\n" % (float(b1), float(b2), float(df),
                                            float(k), s, prm, dg)
                  for b1, b2, df, k, s, prm, dg in queries)
    out = subprocess.run([helper()], input=inp, text=True, check=True,
                         stdout=subprocess.PIPE).stdout.split()
    return [float(x) for x in out]


def load(path):
    with open(path) as f:
        head = f.readline().strip()
        cols = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(cols, l.rstrip("\n").split("\t"))) for l in f
                if l.strip()]
    cells = {}
    for r in rows:
        b1 = float(r["b1"])
        S = r.get("S", "")
        if S in ("", None):
            S = flag_S(r.get("flags", ""))
            if S is None:
                S = (choose_S(float(r["B2"]) - b1)
                     if r.get("s2_path", "poly") == "poly" else 1)
        cells[(int(r["size"]), b1)] = dict(
            size=int(r["size"]), b1=b1, B2=float(r["B2"]), dF=float(r["dF"]),
            k=float(r["k"]), S=int(S), param=int(r.get("param") or 3),
            flags=r.get("flags", ""), total_ms=float(r["total_ms"]),
            printed=r.get("exp_curves_gpu", ""),
            curves_per_s=float(r["curves_per_s"]))
    m = re.search(r"label=(\S+)", head)
    return (m.group(1) if m else os.path.basename(path)), cells


def evaluate(cells):
    keys = sorted(k for k in cells if k[1] in DIGITS)
    ps = probs([(cells[k]["b1"], cells[k]["B2"], cells[k]["dF"],
                 cells[k]["k"], cells[k]["S"], cells[k]["param"],
                 DIGITS[k[1]]) for k in keys])
    for k, p in zip(keys, ps):
        c = cells[k]
        t = c["total_ms"] / 1000.0
        c.update(p=p, exp_curves=1 / p, exp_s=t / p, fph=3600.0 * p / t)
        try:
            v = float(c["printed"])
        except ValueError:
            continue
        if abs(1 / p - v) > (0.5 if v < 1e7 else 0.05 * v):
            print("warning: c%d B1=%g: model %.1f expected curves, the GPU "
                  "run printed %s" % (k[0], k[1], 1 / p, c["printed"]),
                  file=sys.stderr)
    return keys


def wgeo(cells, keys, field):
    num = den = 0.0
    for k in keys:
        w = SIZE_W.get(k[0], 0) * LEVEL_W.get(k[1], 0)
        num += w * math.log(cells[k][field])
        den += w
    return math.exp(num / den) if den > 0 else float("nan")


def fmt_t(s):
    for unit, f in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= f:
            return "%.2f%s" % (s / f, unit)
    return "%.1fs" % s


def report(files):
    loaded = [load(f) for f in files]
    for name, cells in loaded:
        keys = evaluate(cells)
        print("== %s" % name)
        print("%5s %7s %3s %2s %15s %7s %2s %4s %11s %9s %10s %10s %9s" % (
            "size", "B1", "dig", "pm", "B2", "dF", "k", "S", "exp curves",
            "curves/s", "s/curve", "exp time", "factors/h"))
        for k in keys:
            c = cells[k]
            print("%5d %7s %3d %2d %15.0f %7d %2d %4d %11.1f %9.3f %10.4f "
                  "%10s %9.4f" % (k[0], "%g" % k[1], DIGITS[k[1]], c["param"],
                                  c["B2"], c["dF"], c["k"], c["S"],
                                  c["exp_curves"], c["curves_per_s"],
                                  c["total_ms"] / 1000, fmt_t(c["exp_s"]),
                                  c["fph"]))
        print("WEIGHTED factors per hour: %.5f   (curves/s headline %.4f, "
              "%d cells)" % (wgeo(cells, keys, "fph"),
                             wgeo(cells, keys, "curves_per_s"), len(keys)))
    if len(loaded) > 1:
        n0, c0 = loaded[0]
        for name, c in loaded[1:]:
            keys = sorted(set(c0) & set(c))
            keys = [k for k in keys if k[1] in DIGITS]
            print("== %s vs %s over %d common cells: ratio (> 1: %s better)"
                  % (name, n0, len(keys), name))
            print("%5s %7s %10s %10s %10s" % ("size", "B1", "p", "curves/s",
                                              "factors/h"))
            for k in keys:
                print("%5d %7s %10.4f %10.4f %10.4f" % (
                    k[0], "%g" % k[1], c[k]["p"] / c0[k]["p"],
                    c[k]["curves_per_s"] / c0[k]["curves_per_s"],
                    c[k]["fph"] / c0[k]["fph"]))
            a, b = wgeo(c0, keys, "fph"), wgeo(c, keys, "fph")
            ha, hb = (wgeo(c0, keys, "curves_per_s"),
                      wgeo(c, keys, "curves_per_s"))
            print("WEIGHTED factors/h %.5f -> %.5f (x%.4f, %+.2f%%); "
                  "curves/s %.4f -> %.4f (x%.4f)" % (a, b, b / a,
                                                    100 * (b / a - 1), ha, hb,
                                                    hb / ha))


# ---------------------------------------------------------------- validate
RE_PARAMS = re.compile(r"dF=(\d+), k=(\d+), d=")
RE_USING = re.compile(r"Using B1=\S+, B2=(\d+), polynomial (x\^(\d+)|"
                      r"Dickson\((\d+)\)), sigma=(\d):")


def cpu_table(size, b1, param):
    """the parameters and the expected-curves table of a CPU ecm -v run
    (killed once printed; stage 1 is never run)"""
    with open(os.path.join(HERE, "c%d" % size)) as fi:
        p = subprocess.Popen(["stdbuf", "-oL", ECM, "-v", "-param",
                              str(param), "-sigma", "%d:1000" % param,
                              "%d" % b1], stdin=fi, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        lines, info, digits = [], {}, None
        for line in p.stdout:
            lines.append(line)
            m = RE_USING.search(line)
            if m:
                info["B2"] = float(m.group(1))
                info["S"] = (int(m.group(3)) if m.group(3)
                             else -int(m.group(4)))
            m = RE_PARAMS.search(line)
            if m:
                info["dF"], info["k"] = int(m.group(1)), int(m.group(2))
            if line.startswith("Expected number of curves"):
                digits = "next"
            elif digits == "next":
                digits = [int(x) for x in line.split()]
            elif isinstance(digits, list):
                info["table"] = dict(zip(digits, line.split()))
                break
        p.kill()
        p.wait()
    if "table" not in info:
        raise RuntimeError("no table from ecm -v:\n" + "".join(lines[-20:]))
    return info


def validate(specs):
    if not specs:
        specs = ["155:3e6:3", "200:11e6:3", "300:43e6:3", "200:110e6:2",
                 "250:43e6:1", "100:260e6:2", "60:3e6:4", "270:110e6:4"]
    worst = 0.0
    for sp in specs:
        size, b1, param = sp.split(":")
        size, b1, param = int(size), float(b1), int(param)
        info = cpu_table(size, b1, param)
        dig = sorted(info["table"])
        ps = probs([(b1, info["B2"], info["dF"], info["k"], info["S"], param,
                     d) for d in dig])
        out = []
        for d, p in zip(dig, ps):
            printed = info["table"][d]
            try:
                v = float(printed)
            except ValueError:
                continue
            model = 1.0 / p
            # ecm rounds to an integer (or 2 significant digits above 1e7)
            tol = 0.5 / v + 1e-9 if v < 1e7 else 0.05
            rel = abs(model - v) / v
            worst = max(worst, rel / tol)
            out.append("%d:%s/%.6g" % (d, printed, model))
        print("c%d B1=%g param %d (B2=%.0f dF=%d k=%d S=%d): printed/model "
              "%s" % (size, b1, param, info["B2"], info["dF"], info["k"],
                      info["S"], " ".join(out)))
    ok = worst <= 1.0
    print("validate: %s (worst |model - printed| = %.2f of the rounding "
          "tolerance)" % ("OK" if ok else "MISMATCH", worst))
    return ok


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        sys.exit(2)
    if a[0] == "--validate":
        sys.exit(0 if validate(a[1:]) else 1)
    if a[0] == "--measure":
        label = a[1]
        env = dict(os.environ)
        # the -gpu defaults unless told otherwise (bench.py's own defaults
        # are the primary bench: -param 3, the CPU's S)
        env.setdefault("PARAM", "4")
        env.setdefault("SMODE", "gpu")
        i = 2
        while i < len(a):
            opt, val = a[i], a[i + 1]
            key = {"--param": "PARAM", "--extra": "EXTRA", "--b2": "B2",
                   "--smode": "SMODE", "--b2mode": "B2MODE"}[opt]
            env[key] = val
            i += 2
        subprocess.check_call([sys.executable, os.path.join(HERE, "bench.py"),
                               label], env=env)
        report([os.path.join(HERE, "results", label + ".tsv")])
        return
    report(a)


if __name__ == "__main__":
    main()
