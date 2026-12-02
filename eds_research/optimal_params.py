"""Item E: optimal (B1, B2) for CPU ECM, GMP-ECM's strongest stage 2 vs EDS.

usage: optimal_params.py TLEVEL_PROB ECM out.txt file.jsonl ...

Stage 1: measured -param 3 time per unit of B1 (tuned build, e_measure.py),
linear in B1 (checked at 1e6 and 3e6).
Stage 2 models (one per input and family), from MEASURED runs:
  EDS                         time vs covered B2 (top of the covered range)
  GMP-ECM -power 1, any -k    time vs effective B2'   (S = 1)
  GMP-ECM default (Dickson)   time vs effective B2'   (S as printed)
For each family the lower envelope of the measured points (a point is
dropped if another covers at least as much in no more time) is interpolated
linearly in (log B2, log t); outside the measured range the end segments
are extended (EXTRAPOLATED, flagged).  Fit error: leave-one-out on interior
envelope points.  Probability: GMP-ECM's ecmprob (tlevel_prob, -param 3
correction, Brent-Suyama degree of the family; for the Dickson family dF^2 k
of the nearest measured run).  2-D search over B1 = 10^(4..10.5) and B2 =
10^(7..17) in steps of 10^0.02; flatness = range of B1 and of B2 over
which E stays within 1% of the optimum."""
import sys, os, json, math, re, subprocess, collections

prob_bin, ECM, outfile = sys.argv[1], sys.argv[2], sys.argv[3]
recs = []
for f in sys.argv[4:]:
    recs += [json.loads(l) for l in open(f) if l.strip()]
DIG = [35, 40, 45, 50, 55, 60, 65, 70]
STD = {35: 1e6, 40: 3e6, 45: 11e6, 50: 43e6, 55: 110e6, 60: 260e6, 65: 850e6, 70: 2900e6}

rate = {}
for r in recs:
    if "stage1_ms" in r:
        rate.setdefault(r["input"], []).append(r["stage1_ms"] / 1000.0 / r["stage1_B1"])
rate = {k: max(v) for k, v in rate.items()}


def S_of(r):
    m = re.match(r"Dickson\((\d+)\)", r.get("poly", "x^1") or "x^1")
    return -int(m.group(1)) if m else 1


pts = collections.defaultdict(list)          # (inp, fam) -> (cov, t, info)
stdruns = {}
for r in recs:
    if "wall" not in r or r.get("rc", 0) not in (0,):
        continue
    if r.get("build", "tuned") != "tuned" and "cov_hi" not in r:
        continue        # GMP-ECM: tuned build only (EDS does not depend on the tuning)
    if r.get("rss_MB", 0) > float(os.environ.get("MAXRSS_MB", "1e9")):
        continue        # memory budget (item F)
    inp = r["input"]
    if r.get("step2_ms"):          # stage 2 alone ("Step 2 took"), not process wall
        r = dict(r, wall=r["step2_ms"] / 1000.0)
    if "cov_hi" in r:
        pts[(inp, "EDS")].append((float(r["cov_hi"]), r["wall"], dict(D=r.get("D"), rss=r.get("rss_MB"))))
    elif "B2eff" in r:
        S = S_of(r)
        fam = "P1" if S == 1 else "DEF"
        v = r.get("variant", "")
        cfg = ("p1" if fam == "P1" else "def") + " k=%d" % r["k"]
        if v.endswith("mm") or (v == "def" and r.get("B1", 0) >= 2.9e9 and inp == "c300"):
            cfg += " mm"
        pts[(inp, fam)].append((float(r["B2eff"]), r["wall"], dict(S=S, nr=r["dF"] ** 2 * r["k"], cfg=cfg,
                                                                    rss=r.get("rss_MB"))))
        if v == "def" and r.get("B2run") is None:
            stdruns[(inp, r["B1"])] = (float(r["B2eff"]), r["wall"], S, r["dF"] ** 2 * r["k"])


def envelope(p):
    p = sorted(p, key=lambda x: (x[0], x[1]))
    env = []
    for c, t, i in p:
        # drop points dominated by a later point (more coverage, less time)
        if any(c2 >= c * 0.99 and t2 <= t and (c2, t2) != (c, t) for c2, t2, _ in p):
            # (coverage within 1% counts as equal: the same B2 under two memory limits)
            continue
        env.append((c, t, i))
    return env


class Model:
    def __init__(self, env):
        self.e = env
        self.x = [math.log(c) for c, _, _ in env]
        self.y = [math.log(t) for _, t, _ in env]

    def __call__(self, B2):
        x = math.log(B2)
        xs, ys = self.x, self.y
        if len(xs) == 1:
            return math.exp(ys[0]), True
        if x <= xs[0]:
            i, ext = 0, x < xs[0]
        elif x >= xs[-1]:
            i, ext = len(xs) - 2, x > xs[-1]
        else:
            i = max(j for j in range(len(xs) - 1) if xs[j] <= x)
            ext = False
        s = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
        return math.exp(ys[i] + s * (x - xs[i])), ext

    def info(self, B2):
        return min(self.e, key=lambda p: abs(math.log(p[0] / B2)))[2]

    def loo(self):
        err = []
        for j in range(1, len(self.e) - 1):
            m = Model(self.e[:j] + self.e[j + 1:])
            t, _ = m(self.e[j][0])
            err.append(abs(t / self.e[j][1] - 1))
        return err


models = {k: Model(envelope(v)) for k, v in pts.items()}
lines_out = []
P = lines_out.append
P("Stage-2 models (lower envelope of MEASURED runs, log-log interpolation):")
for (inp, fam), m in sorted(models.items()):
    err = m.loo()
    P("  %s %-3s %2d points, B2 %.3g..%.3g, leave-one-out error max %.0f%% mean %.0f%%"
      % (inp, fam, len(m.e), m.e[0][0], m.e[-1][0], 100 * max(err) if err else 0,
         100 * sum(err) / len(err) if err else 0))

# batched probabilities
cache = {}


def probs(qs):
    need = [q for q in qs if q not in cache]
    if need:
        inp = "".join("%.10g %.10g %.10g 1 %d 3 %d\n" % (B1, B2, math.sqrt(nr), S, d) for (B1, B2, nr, S, d) in need)  # tlevel_prob takes dF and k, nr = dF^2 k
        o = subprocess.run([prob_bin], input=inp, capture_output=True, text=True).stdout.split()
        for q, v in zip(need, o):
            cache[q] = float(v)
    return [cache[q] for q in qs]


G1 = [10 ** (4 + 0.02 * i) for i in range(int(6.5 / 0.02) + 1)]
G2 = [10 ** (7 + 0.02 * i) for i in range(int(10 / 0.02) + 1)]
res = {}
for inp in ("c200", "c300"):
    for fam in ("EDS", "P1", "DEF"):
        m = models.get((inp, fam))
        if m is None:
            continue
        lo, hi = m.e[0][0], m.e[-1][0]
        for d in DIG:
            grid = []
            qs = []
            for B1 in G1:
                for B2 in G2:
                    if B2 < 10 * B1 or B2 < lo * 0.999 or B2 > hi * 1.001:
                        continue
                    info = m.info(B2)
                    S = info.get("S", 1)
                    nr = info.get("nr", 1)
                    grid.append((B1, B2))
                    qs.append((B1, B2, nr, S, d))
            ps = probs(qs)
            best = None
            ev = []
            for (B1, B2), p in zip(grid, ps):
                if p <= 0:
                    continue
                t2, ext = m(B2)
                E = (rate[inp] * B1 + t2) / p
                ev.append((E, B1, B2, t2, p, ext))
                if best is None or E < best[0]:
                    best = (E, B1, B2, t2, p, ext)
            near = [x for x in ev if x[0] <= best[0] * 1.01]
            edge = best[2] > hi / 1.05 or best[2] < lo * 1.05
            res[(inp, fam, d)] = dict(E=best[0], B1=best[1], B2=best[2], t2=best[3], p=best[4], ext=edge,
                                      B1r=(min(x[1] for x in near), max(x[1] for x in near)),
                                      B2r=(min(x[2] for x in near), max(x[2] for x in near)),
                                      info=m.info(best[2]))


def rnd(x):
    """round to 1 significant digit if it changes E by < 1%, else 2"""
    e = math.floor(math.log10(x))
    for sig in (1, 2):
        r = round(x / 10 ** (e - sig + 1)) * 10 ** (e - sig + 1)
        if sig == 2 or abs(math.log(r / x)) < 0.05:
            return r
    return x


def fmt(x):
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    s = ("%.1f" % m).rstrip("0").rstrip(".")
    return "%se%d" % (s, e)


def fmtt(sec):
    if sec < 3600:
        return "%.0fs" % sec
    if sec < 86400 * 2:
        return "%.1fh" % (sec / 3600)
    if sec < 86400 * 365:
        return "%.1fd" % (sec / 86400)
    return "%.1fy" % (sec / 86400 / 365)


# EDS plan (D, memory) at the recommended B2; -maxmem 12000 as in the
# measured runs at B2 >= 3e14 (it changes nothing below)
def plan(inp, B2):
    cmd = ("ulimit -v 16000000; ECM_EDS_PLAN=1 exec timeout 60 %s -v -eds -maxmem %s "
           "-resume bench_out/%s.save 1e6 %d" % (ECM, os.environ.get("PLANMEM", "12000"), inp, B2))
    o = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
    m = re.search(r"D=(\d+) phi=\d+ l=2\^(\d+) K=\d+ model [\d.]+s (\d+)MB", o)
    return (int(m.group(1)), int(m.group(3))) if m else (None, None)


def best_gmp(inp, d):
    return min((res[(inp, f, d)] for f in ("P1", "DEF") if (inp, f, d) in res), key=lambda x: x["E"])


with open(outfile, "w") as fo:
    W = fo.write
    for inp in ("c200", "c300"):
        W("\n%s = %d-digit input, stage 1 = %.3f us x B1 (measured)\n"
          % (inp, 200 if inp == "c200" else 300, rate[inp] * 1e6))
        W("dig| standard: B1   B2'     curves  E[t]   | GMP-ECM best: B1  B2'     config        curves  E[t]\n")
        W("   | EDS best:   B1   B2      D         MB   curves  E[t]   | EDS/std EDS/GMP\n")
        for d in DIG:
            B1s = STD[d]
            sr = stdruns.get((inp, B1s))
            if sr:
                B2s, t2s, S, nr = sr
                ps = probs([(B1s, B2s, nr, S, d)])[0]
                Es = (rate[inp] * B1s + t2s) / ps
                std = "%-6s %-7s %-7s %-6s" % (fmt(B1s), fmt(B2s), "%.0f" % (1 / ps), fmtt(Es))
            else:
                Es = None
                std = "%-6s %-22s" % (fmt(B1s), "(not measured)")
            g = best_gmp(inp, d)
            e = res[(inp, "EDS", d)]
            D, mb = plan(inp, rnd(e["B2"]))
            cfg = g["info"].get("cfg", "")
            gm = g["info"].get("rss") or 0
            W("%-3d| %s | %-6s %-7s %-13s %-7s %-6s %5.1fG\n" % (
                d, std, fmt(rnd(g["B1"])), fmt(rnd(g["B2"])) + ("*" if g["ext"] else ""), cfg[:13],
                "%.0f" % (1 / g["p"]), fmtt(g["E"]), gm / 1024.))
            W("   | %-6s %-8s %-9s %-5s %-7s %-6s | %-7s %.3f\n" % (
                fmt(rnd(e["B1"])), fmt(rnd(e["B2"])) + ("*" if e["ext"] else ""), D, mb,
                "%.0f" % (1 / e["p"]), fmtt(e["E"]), ("%.3f" % (e["E"] / Es)) if Es else "-",
                e["E"] / g["E"]))
        W("flatness: ranges of B1 and B2 with E within 1% of the optimum\n")
        for d in DIG:
            g = best_gmp(inp, d)
            e = res[(inp, "EDS", d)]
            W("  %d  GMP B1 %s-%s B2 %s-%s | EDS B1 %s-%s B2 %s-%s\n" % (
                d, fmt(g["B1r"][0]), fmt(g["B1r"][1]), fmt(g["B2r"][0]), fmt(g["B2r"][1]),
                fmt(e["B1r"][0]), fmt(e["B1r"][1]), fmt(e["B2r"][0]), fmt(e["B2r"][1])))
    W("\nStage-2 models (lower envelope of measured runs, log-log interpolation):\n")
    for l in lines_out[1:]:
        W(l + "\n")
json.dump({"%s %s %d" % k: {kk: (vv if not isinstance(vv, tuple) else list(vv)) for kk, vv in v.items()}
           for k, v in res.items()}, open(outfile + ".json", "w"), indent=0, default=str)
print(open(outfile).read())
