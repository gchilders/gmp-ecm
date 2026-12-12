#!/usr/bin/env python3
"""analyse.py WORK RESULTS -- tables A-D of gpu_dev/curves/REPORT.md.

Reads the raw group-order records written by worker.gp (WORK/raw/<class>/*),
the GPU bench cells (gpu_dev/bench/results/final_defaults.tsv) and GMP-ECM's
probability model (WORK/model_prob, rho.c ecmprob), and writes
RESULTS/{A_valuations,B_success,C_model,D_fph}.{tsv,md}.
"""
import glob, math, os, subprocess, sys
from collections import defaultdict
import numpy as np

WORK, RES = sys.argv[1], sys.argv[2]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SMALL = [2, 3, 5, 7, 11, 13]
FAMS = ["P0", "P1", "P2", "P3", "E12", "E2x8", "T2x4", "T2x4g2", "T2x4h",
        "T6", "T8", "S11", "S94"]
EXTRA = ["T2x4q", "T2x4r", "T2x4e"]
LABEL = {
    "P0": "GMP-ECM param 0 (Suyama, random sigma)",
    "P1": "GMP-ECM param 1 (A=4d-2, d=s^2/2^64, x0=2)",
    "P2": "GMP-ECM param 2 (Z/6 family on y^2=x^3+36, x0=2)",
    "P3": "GMP-ECM param 3 (A=4d-2, d=s/2^32, x0=2)",
    "E12": "Edwards a=1, Z/12 (Montgomery family, EECM Thm 7.8)",
    "E2x8": "Edwards a=1, Z/2xZ/8 (Atkin-Morain, EECM Thm 7.3)",
    "T2x4": "tw. Edwards a=-1, Z/2xZ/4 (Starfish Thm 3.3)",
    "T2x4g2": "a=-1 Z/2xZ/4, e=g^2 (BBBKM Cor 3.8)",
    "T2x4h": "a=-1 Z/2xZ/4, e=(g-1/g)/2 (BBBKM 3.4.2)",
    "T2x4q": "a=-1 Z/2xZ/4, e=g^2/2 (BBBKM Table 3)",
    "T2x4r": "a=-1 Z/2xZ/4, e=(2g^2+2g+1)/(2g+1) (BBBKM Table 3, as read)",
    "T2x4e": "a=-1 Z/2xZ/4, e=g rational (generic)",
    "T6": "tw. Edwards a=-1, Z/6 (Starfish Thm 5.4)",
    "T8": "tw. Edwards a=-1, Z/8 (Starfish Thm 4.4)",
    "S11": "Montgomery Suyama-11 (BBBKM 3.5.1)",
    "S94": "Montgomery Suyama-9/4 (BBBKM 3.5.3)",
}
# published average valuations (v2, v3): BBBKM Table 4 / Sec. 3.3-3.4,
# EECM Sec. 7 (Z/12: 11/3, 5/3), BBBKM Thm 2.19 generic values
GEN = {3: 87 / 128, 5: 695 / 2304}
PUB = {"P0": (10 / 3, 27 / 16), "S11": (11 / 3, 27 / 16),
       "S94": (11 / 3, 27 / 16), "T6": (11 / 3, 27 / 16),
       "T2x4": (14 / 3, 87 / 128), "T2x4e": (14 / 3, 87 / 128),
       "T2x4h": (16 / 3, 87 / 128), "T2x4g2": (29 / 6, 87 / 128),
       "T2x4q": (29 / 6, 87 / 128), "T2x4r": (29 / 6, 87 / 128),
       "E12": (11 / 3, 5 / 3)}
# GMP-ECM's corrections (ecm.c): exp(alpha_f - alpha_Suyama)
GMPECM_C = {"P0": 1.0, "P2": 1.0, "P1": 0.416384512396064,
            "P3": 0.330484606500389}

# B1 values of part B per class, default B2 of the CPU binary for each B1
B2DEF = {3000: 224406, 11000: 1873422, 20000: 3804582, 50000: 12746592,
         100000: 40868532, 250000: 128992510, 500000: 348010752,
         1000000: 1045563762}
BPAIRS = {"d20": [3000, 11000, 50000], "d25": [20000, 100000, 500000],
          "d30": [250000, 1000000]}
MAIN = {"d20": 11000, "d25": 100000, "d30": 1000000}

# --------------------------------------------------------------- loading
def load(cls):
    """per family: list of (j, v[6], mid[(q,e)], C); primes {j: p}"""
    recs, primes = defaultdict(list), {}
    for fn in sorted(glob.glob(os.path.join(WORK, "raw", cls, "[0-9][0-9][0-9]"))):
        if not os.path.exists(fn + ".done"):
            continue
        with open(fn) as f:
            for line in f:
                a = line.rstrip("\n").split("\t")
                if a[0] == "p":
                    primes[int(a[1])] = int(a[2])
                    continue
                v = tuple(int(x) for x in a[2:8])
                mid = () if a[8] == "-" else tuple(
                    tuple(int(y) for y in x.split(":")) for x in a[8].split(","))
                recs[a[0]].append((int(a[1]), v, mid, int(a[9])))
    for f in recs:
        recs[f].sort()
    return recs, primes

def maxpow(l, B1):
    e = 0
    while l ** (e + 1) <= B1:
        e += 1
    return e

def success(rec, B1, B2):
    _, v, mid, C = rec
    for l, e in zip(SMALL, v):
        if e > maxpow(l, B1):
            return 0
    big = []
    for q, e in mid:
        if q <= B1:
            if e > maxpow(q, B1):
                return 0
        else:
            big.append((q, e))
    if C == -1:
        return 0
    if C > 1:
        big.append((C, 1))
    if not big:
        return 1
    if len(big) == 1 and big[0][1] == 1 and big[0][0] <= B2:
        return 1
    return 0

# --------------------------------------------------------------- model
MODEL = os.path.join(WORK, "model_prob")
def model(queries):
    """queries (B1, B2, nr, S, log10N) -> ecmprob"""
    inp = "".join("%r %r %r %d %r\n" % q for q in queries)
    out = subprocess.run([MODEL], input=inp, text=True, check=True,
                         stdout=subprocess.PIPE).stdout.split()
    return [float(x) for x in out]

def generic_tail(lmin=17, lmax=100000):
    """sum over primes l >= lmin of (E v_l - 1/(l-1)) log l for a curve with
    surjective mod-l^k images (BBBKM Thm 2.19 with n = 1)"""
    s = 0.0
    sieve = np.ones(lmax + 1, bool); sieve[:2] = False
    for i in range(2, int(lmax ** .5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    for l in np.nonzero(sieve)[0]:
        if l < lmin:
            continue
        l = float(l)
        g = (l * l - 1) * (l * l - l)
        ev = l / (l - 1) * (l ** 3 - 2 * l - 1) / g + l * (2 * l + 1) / ((l - 1) * (l + 1)) / g
        s += (ev - 1 / (l - 1)) * math.log(l)
    return s

def write(name, header, rows, md_header=None, md_rows=None):
    with open(os.path.join(RES, name + ".tsv"), "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    if md_rows is not None:
        with open(os.path.join(RES, name + ".md"), "w") as f:
            h = md_header or header
            f.write("| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n")
            for r in md_rows:
                f.write("| " + " | ".join(str(x) for x in r) + " |\n")

# =============================================================== A
classesA = ["b30", "b40", "b60", "d20", "d25", "d30"]
data = {c: load(c) for c in classesA}
TAIL = generic_tail()
alpha = {}          # pooled over all classes: f -> (alpha13, se)
vals = {}           # f -> (mean v[6], se v[6], n)
rowsA, mdA = [], []
for f in FAMS + EXTRA:
    allv = []
    per_class = {}
    for c in classesA:
        r = data[c][0].get(f, [])
        if not r:
            continue
        V = np.array([x[1] for x in r], float)
        per_class[c] = V.mean(0)
        allv.append(V)
    V = np.concatenate(allv)
    n = len(V)
    m, se = V.mean(0), V.std(0, ddof=1) / math.sqrt(n)
    w = np.array([math.log(l) for l in SMALL])
    rnd = np.array([1 / (l - 1) for l in SMALL])
    a_each = (V - rnd) @ w
    a, ase = a_each.mean(), a_each.std(ddof=1) / math.sqrt(n)
    alpha[f] = (a, ase)
    vals[f] = (m, se, n)
    spread = max(abs(per_class[c][0] - m[0]) for c in per_class)
    rowsA.append([f, n] + ["%.4f" % x for x in m] + ["%.4f" % x for x in se]
                 + ["%.4f" % a, "%.4f" % ase, "%.4f" % spread]
                 + ["%.4f" % per_class.get(c, [float("nan")])[0] for c in classesA])
a2 = alpha["P2"][0]
for f in FAMS + EXTRA:
    m, se, n = vals[f]
    a, ase = alpha[f]
    pub = PUB.get(f)
    pubs = ("%.3f / %.3f" % pub) if pub else "-"
    mdA.append([f, LABEL[f], n, "%.3f" % m[0], "%.3f" % m[1], "%.3f" % m[2],
                "%.3f" % m[3], "%.3f" % m[4], "%.3f" % m[5], pubs,
                "%.3f ± %.3f" % (a, ase), "%+.3f" % (a - a2),
                "%.3f" % math.exp(a - a2)])
write("A_valuations",
      ["fam", "n", "v2", "v3", "v5", "v7", "v11", "v13", "se2", "se3", "se5",
       "se7", "se11", "se13", "alpha13", "alpha_se", "v2_class_spread"]
      + ["v2_" + c for c in classesA], rowsA,
      ["fam", "family", "n", "E v2", "E v3", "E v5", "E v7", "E v11", "E v13",
       "published v2 / v3", "alpha (l<=13)", "alpha - alpha_P2", "c = exp(Δalpha)"],
      mdA)

# GMP-ECM constants check
chk = []
for f in ["P1", "P3", "P2"]:
    d = alpha[f][0] - alpha["P0"][0]
    se = math.hypot(alpha[f][1], alpha["P0"][1])
    chk.append([f, "%.4f" % math.exp(d), "%.4f" % GMPECM_C[f],
                "[%.4f, %.4f]" % (math.exp(d - 2 * se), math.exp(d + 2 * se))])
chk.append(["P0 alpha(all l)", "%.4f" % (alpha["P0"][0] + TAIL), "3.134 (ECM_EXTRA_SMOOTHNESS)", "tail l>=17: %.4f" % TAIL])
write("A_gmpecm_constants", ["fam", "measured exp(alpha_f - alpha_P0)",
      "GMP-ECM ecm.c", "95% CI"], chk, None, chk)

# =============================================================== B
rowsB, mdB = [], []
partB = {}   # (cls, B1) -> f -> (ratio, se_ratio, s_f, n)
pmean = {}
for cls in ["d20", "d25", "d30"]:
    recs, primes = data[cls]
    js = sorted(set.intersection(*[set(x[0] for x in recs[f]) for f in FAMS]))
    jset = set(js)
    pmean[cls] = [primes[j] for j in js]
    for B1 in BPAIRS[cls]:
        B2 = B2DEF[B1]
        X = {}
        for f in FAMS:
            X[f] = np.array([success(r, B1, B2) for r in recs[f] if r[0] in jset], float)
        n = len(js)
        y = X["P2"]
        my = y.mean()
        partB[(cls, B1)] = {}
        for f in FAMS:
            x = X[f]; mx = x.mean()
            r = mx / my
            cov = np.cov(x, y)
            var = (cov[0, 0] / mx ** 2 + cov[1, 1] / my ** 2
                   - 2 * cov[0, 1] / (mx * my)) / n
            sr = r * math.sqrt(var)
            partB[(cls, B1)][f] = (r, sr, mx, n)
            rowsB.append([cls, B1, B2, f, n, int(x.sum()), "%.5g" % mx,
                          "%.4f" % r, "%.4f" % sr])
for cls in ["d20", "d25", "d30"]:
    for B1 in BPAIRS[cls]:
        d = partB[(cls, B1)]
        mdB.append([cls, "%g" % B1, "%.3g" % B2DEF[B1], d["P2"][3],
                    "%.2e" % d["P2"][2]] +
                   ["%.3f ± %.3f" % (d[f][0], d[f][1]) for f in FAMS if f != "P2"])
write("B_success", ["class", "B1", "B2", "fam", "n", "successes", "p_hat",
                    "ratio_to_P2", "se_ratio"], rowsB,
      ["class", "B1", "B2", "n", "p(P2)"] + [f for f in FAMS if f != "P2"], mdB)

# =============================================================== C
# model ratio for part-B cells: average model probability over the sampled
# primes (binned in log10 p), effective size p / c
def model_avg(cls, B1, B2, logc, nr=1.0, S=1):
    lp = np.log10(np.array(pmean[cls], float))
    edges = np.linspace(lp.min(), lp.max() + 1e-9, 25)
    cnt, _ = np.histogram(lp, edges)
    mids = (edges[:-1] + edges[1:]) / 2
    q = [(B1, B2, nr, S, x - logc / math.log(10)) for x in mids]
    pr = np.array(model(q))
    return float((pr * cnt).sum() / cnt.sum())

rowsC1, mdC1 = [], []
fitc = {}
for f in FAMS:
    if f == "P2":
        continue
    lc_alpha = alpha[f][0] - alpha["P2"][0]
    ests = []
    for cls in ["d20", "d25", "d30"]:
        for B1 in BPAIRS[cls]:
            B2 = B2DEF[B1]
            base = model_avg(cls, B1, B2, 0.0)
            rm = model_avg(cls, B1, B2, lc_alpha) / base
            r, sr, _, _ = partB[(cls, B1)][f]
            # invert the model: log c such that model ratio = observed ratio
            def inv(target):
                lo, hi = -4.0, 4.0
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if model_avg(cls, B1, B2, mid) / base < target:
                        lo = mid
                    else:
                        hi = mid
                return (lo + hi) / 2
            if not (math.isfinite(r) and math.isfinite(sr)):
                r, sr = float("nan"), float("nan")
                lc = lcl = lch = float("nan")
            else:
                lc = inv(r); lcl = inv(max(r - sr, 1e-6)); lch = inv(r + sr)
            se_lc = (lch - lcl) / 2
            if B1 == MAIN[cls] and se_lc > 0 and math.isfinite(r):
                ests.append((lc, se_lc))
            rowsC1.append([f, cls, B1, "%.4f" % r, "%.4f" % sr, "%.4f" % rm,
                           "%.4f" % lc, "%.4f" % se_lc, "%.4f" % lc_alpha])
            mdC1.append([f, cls, "%g" % B1, "%.3f ± %.3f" % (r, sr), "%.3f" % rm,
                         "%+.3f" % ((r - rm) / sr if sr > 0 else 0)])
    if not ests:
        ests = [(lc_alpha, 1.0)]
    wts = [1 / s ** 2 for _, s in ests]
    lc = sum(w * x for w, (x, _) in zip(wts, ests)) / sum(wts)
    se = 1 / math.sqrt(sum(wts))
    chi2 = sum(((x - lc) / s) ** 2 for x, s in ests)
    fitc[f] = (lc, se, lc_alpha, chi2)
write("C_model_check", ["fam", "class", "B1", "obs_ratio", "se", "model_ratio_alpha",
                        "fitted_logc", "se_logc", "alpha_logc"], rowsC1,
      ["fam", "class", "B1", "observed ratio to P2", "model ratio (c from A)",
       "(obs-model)/se"], mdC1)

# pooled validation of the model's c-dependence: in each part-B cell compare
# every family with the mean over all 13 families (removes the common-mode
# noise of a single reference such as P2), and fit
#   ln(obs_f / obs_mean) = a + lam * ln(model_f / model_mean)
# with weights = successes (Poisson).  lam = 1: the model maps the Part-A
# corrections c to success probabilities exactly as observed.
def fit_lam(cells_used, fams):
    X, Y, Wt = [], [], []
    for (cls, B1) in cells_used:
        B2 = B2DEF[B1]
        obs = {f: partB[(cls, B1)][f][2] * partB[(cls, B1)][f][3] for f in fams}
        mod = {f: model_avg(cls, B1, B2, 0.0 if f == "P2" else fitc[f][2]) for f in fams}
        lo = math.log(sum(obs.values()) / len(fams)); lm = math.log(sum(mod.values()) / len(fams))
        for f in fams:
            if obs[f] > 0:
                X.append(math.log(mod[f]) - lm); Y.append(math.log(obs[f]) - lo); Wt.append(obs[f])
    X, Y, Wt = map(np.array, (X, Y, Wt))
    A = np.vstack([np.ones_like(X), X]).T
    Wm = np.diag(Wt)
    cov = np.linalg.inv(A.T @ Wm @ A)
    beta = cov @ A.T @ Wm @ Y
    res = Y - A @ beta
    chi2 = float((Wt * res ** 2).sum())
    return beta[1], math.sqrt(cov[1, 1]), chi2, len(X) - 2
LAM = {}
rowsL = []
main_cells = [(c, MAIN[c]) for c in ["d20", "d25", "d30"]]
all_cells = [(c, b) for c in ["d20", "d25", "d30"] for b in BPAIRS[c]]
for name, cl in (("main B1 per class", main_cells), ("all 8 cells (correlated)", all_cells)):
    for fname, fl in (("all 13 families", FAMS),
                      ("without P1, P3", [f for f in FAMS if f not in ("P1", "P3")])):
        lam, se, chi2, dof = fit_lam(cl, fl)
        LAM[(name, fname)] = (lam, se)
        rowsL.append([name, fname, "%.3f ± %.3f" % (lam, se), "%.1f / %d" % (chi2, dof)])
write("C_lambda", ["cells", "families", "lambda", "chi2 / dof"], rowsL,
      None, rowsL)

# real targets
cells = {}
with open(os.path.join(ROOT, "gpu_dev/bench/results/final_defaults.tsv")) as fi:
    fi.readline()
    cols = fi.readline().rstrip("\n").split("\t")
    for l in fi:
        r = dict(zip(cols, l.rstrip("\n").split("\t")))
        cells[(int(r["size"]), float(r["b1"]))] = r
DIG = {3e6: 40, 11e6: 45, 43e6: 50, 110e6: 55, 260e6: 60}
LEVEL_W = {3e6: 0.1, 11e6: 0.25, 43e6: 0.3, 110e6: 0.25, 260e6: 0.1}
SIZE_W = {60: 0.03, 100: 0.07, 155: 0.15, 200: 0.20, 250: 0.20, 270: 0.15, 300: 0.20}
lev = {}
for (s, b1), r in cells.items():
    lev[b1] = (float(r["B2"]), float(r["dF"]) ** 2 * float(r["k"]), int(r["S"]))
OFFS = np.linspace(-0.25, 0.25, 21)
def pratio(b1, logc):
    """model probability ratio p(N/c)/p(N), N = 10^(digits-0.5); both
    averaged over log10 N +- 0.25 to smooth the grid jitter of rho.c's
    tabulated Dickman functions (about +-0.5 % on a ratio otherwise)"""
    B2, nr, S = lev[b1]
    l = DIG[b1] - 0.5
    q = [(b1, B2, nr, S, l + o) for o in OFFS] + \
        [(b1, B2, nr, S, l + o - logc / math.log(10)) for o in OFFS]
    pr = model(q)
    p0, p1 = sum(pr[:len(OFFS)]), sum(pr[len(OFFS):])
    return p1 / p0, p0 / len(OFFS)
rowsC2, mdC2 = [], []
PR = {}
for f in FAMS:
    lcA = 0.0 if f == "P2" else fitc[f][2]
    lcB, seB = (0.0, 0.0) if f == "P2" else fitc[f][:2]
    row = [f]
    PR[f] = {}
    for b1 in sorted(DIG):
        ra, p0 = pratio(b1, lcA)
        rb, _ = pratio(b1, lcB)
        rbl, _ = pratio(b1, lcB - 2 * seB)
        rbh, _ = pratio(b1, lcB + 2 * seB)
        PR[f][b1] = (ra, rb, rbl, rbh)
        row += ["%.3f" % ra, "%.3f [%.3f, %.3f]" % (rb, rbl, rbh)]
    rowsC2.append(row)
    mdC2.append([f, "%.3f" % math.exp(lcA),
                 "%.3f ± %.3f" % (math.exp(lcB), math.exp(lcB) * seB) if f != "P2" else "1",
                 "%.1f" % (fitc[f][3] if f != "P2" else 0)] +
                ["%.3f / %.3f" % (PR[f][b1][0], PR[f][b1][1]) for b1 in sorted(DIG)])
write("C_targets", ["fam"] + sum([["%g_alpha" % b, "%g_fitB" % b] for b in sorted(DIG)], []),
      rowsC2, ["fam", "c from A", "c fitted to B", "chi2 (2 dof)"] +
      ["%d dig, B1=%g (A / B)" % (DIG[b], b) for b in sorted(DIG)], mdC2)

# =============================================================== D
SQ = 0.78
COST = {  # stage-1 M-equivalents per bit (see REPORT.md)
    "P2": 5 + 4 * SQ,
    "P3": 7.05, "P1": 7.05 + 0.1,   # one-row products by s (entry D: x1.02 of P3)
    "P0": 6 + 4 * SQ, "S11": 6 + 4 * SQ, "S94": 6 + 4 * SQ,
}
DERATE = 0.8
def ed_cost(add, w):
    return 3 + 4 * SQ + add / (w + 1)
VARIANTS = []
for f in FAMS:
    if f in ("E12", "E2x8"):
        for w in (8, 10):
            VARIANTS.append((f, "Edwards a=1, w=%d" % w, ed_cost(9, w)))
        VARIANTS.append((f, "Montgomery form, existing kernel (full A, x0)", 6 + 4 * SQ))
    elif f.startswith("T"):
        for w in (8, 10):
            VARIANTS.append((f, "Edwards a=-1, w=%d" % w, ed_cost(8, w)))
        VARIANTS.append((f, "Montgomery form, existing kernel (full A, x0)", 6 + 4 * SQ))
    else:
        VARIANTS.append((f, {"P2": "existing kernel (current default)",
                             "P3": "existing kernel (small d)",
                             "P1": "existing kernel (small s)"}.get(
                                 f, "existing kernel (full A, x0)"), COST[f]))
rowsD, mdD = [], []
def wgeo(vals):
    num = den = 0.0
    for (s, b1), v in vals.items():
        w = SIZE_W[s] * LEVEL_W[b1]
        num += w * math.log(v); den += w
    return math.exp(num / den)
for f, how, cost in VARIANTS:
    cr = cost / COST["P2"]
    out = {}
    # which: 0 alpha-c, 1 fitted-c, 2 fitted-2se, 3 fitted+2se,
    # 4 fitted-c with the stage-1 cost difference derated to DERATE of the
    # M-count (the measured -param 2 / -param 3 stage-1 ratio, x1.106-1.136,
    # realises ~0.8 of the M-count's 8.12/7.05 = 1.152)
    # 5, 6: c from A with the probability gain scaled by lambda -/+ 2 se
    # (pooled part-B validation); 7: lambda - 2 se and derated cost
    lam, lse = LAM[("main B1 per class", "all 13 families")]
    for which in range(8):
        g = {}
        c_r = cr if which in (0, 1, 2, 3, 5, 6) else 1 + DERATE * (cr - 1)
        for (s, b1), r in cells.items():
            s1, s2 = float(r["s1_ms"]), float(r["s2_ms"])
            tr = (s1 + s2) / (s1 * c_r + s2)
            if which <= 3:
                pr = PR[f][b1][which]
            elif which == 4:
                pr = PR[f][b1][1]
            else:
                pr = PR[f][b1][0] ** (lam + (2 if which == 6 else -2) * lse)
            g[(s, b1)] = pr * tr
        out[which] = wgeo(g)
    perlev = []
    for b1 in sorted(DIG):
        g = {}
        for (s, bb), r in cells.items():
            if bb != b1:
                continue
            s1, s2 = float(r["s1_ms"]), float(r["s2_ms"])
            g[(s, bb)] = PR[f][b1][0] * (s1 + s2) / (s1 * cr + s2)
        perlev.append(wgeo(g))
    rowsD.append([f, how, "%.3f" % cost, "%.4f" % cr, "%.4f" % out[0],
                  "%.4f" % out[1], "%.4f" % out[2], "%.4f" % out[3], "%.4f" % out[4],
                  "%.4f" % out[5], "%.4f" % out[6], "%.4f" % out[7]]
                 + ["%.4f" % x for x in perlev])
    mdD.append([f, how, "%.2f" % cost, "%.3f" % cr,
                "**%.3f** [%.3f, %.3f]" % (out[0], out[5], out[6]), "%.3f" % out[7],
                "%.3f [%.3f, %.3f]" % (out[1], out[2], out[3]), "%.3f" % out[4]]
               + ["%.3f" % x for x in perlev])
write("D_fph", ["fam", "variant", "M_per_bit", "cost_ratio", "fph_alpha",
                "fph_fitB", "fph_fitB_lo", "fph_fitB_hi", "fph_fitB_derated",
                "fph_alpha_lamlo", "fph_alpha_lamhi", "fph_alpha_lamlo_derated"] +
      ["alpha_%g" % b for b in sorted(DIG)], rowsD,
      ["fam", "stage-1 variant", "M-eq/bit", "s1 cost / P2",
       "f/h vs P2: c from A [lambda 95%]", "low: lambda-2se, cost derated",
       "c fitted to B per family [95%]", "same, cost derated"]
      + ["B1=%g (c from A)" % b for b in sorted(DIG)], mdD)
print("done")
