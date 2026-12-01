#!/usr/bin/env python3
"""sp_measure.py -- stage-1 time per curve of the special-form Edwards
stage 1 (N | 2^n -/+ 1, PERF_LOG.md entry H) against the generic one,
same binary: "-base2 +-n" forces the special arithmetic, "-nobase2" the
generic; a third run at B1 = 1000 records what the default chooses.

Inputs: N = a product of cyclotomic factors Phi_d(2) of 2^n -/+ 1 (the
largest one always included, prime factors below 1000 removed: the time
depends on the bits only) whose bit count is closest to FRAC n, with n
the exponent near the case's n0 (same L_F) that comes closest.  Each run: "ecm -gpu -v -sigma
4:1000 B1 0" at the default curve count; stage-1 time per curve = the
"ms of GPU time" of "Computing ... Step 1" / curves (median of REPS).

Usage: sp_measure.py [B1]   (env ECM, GPU_LOCK, CASES="504:-1 700:1 ...",
FRACS="1 0.9 0.8 0.75 0.7", REPS)
"""
import fcntl, os, re, statistics, subprocess, sys
import gmpy2
from gmpy2 import mpz

HERE = os.path.dirname(os.path.abspath(__file__))
ECM = os.environ.get("ECM", os.path.join(HERE, "..", "..", "ecm"))
LOCK = os.environ.get("GPU_LOCK")
B1 = sys.argv[1] if len(sys.argv) > 1 else "300000"
REPS = int(os.environ.get("REPS", "1"))
CASES = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in
         os.environ.get("CASES", "504:-1 504:1 700:-1 700:1 1000:-1 "
                        "1000:1").split()]
FRACS = [float(x) for x in os.environ.get("FRACS",
                                          "1 0.9 0.8 0.75 0.7").split()]


def mobius(k):
    r, p = 1, 2
    while p * p <= k:
        if k % p == 0:
            k //= p
            if k % p == 0:
                return 0
            r = -r
        p += 1
    return -r if k > 1 else r


def phi2(d):
    """Phi_d(2)"""
    num, den = mpz(1), mpz(1)
    for e in range(1, d + 1):
        if d % e == 0:
            m = mobius(d // e)
            if m == 1:
                num *= (mpz(1) << e) - 1
            elif m == -1:
                den *= (mpz(1) << e) - 1
    return num // den


def pieces(n, sg):
    """the Phi_d(2) whose product is 2^n + sg"""
    if sg < 0:
        ds = [d for d in range(1, n + 1) if n % d == 0]
    else:
        ds = [d for d in range(1, 2 * n + 1) if (2 * n) % d == 0
              and n % d != 0]
    return [(d, phi2(d)) for d in ds]


def input_n(n, sg, frac):
    ps = []
    for d, v in pieces(n, sg):
        q = 2
        while q < 1000:
            while v % q == 0:
                v //= q
            q = int(gmpy2.next_prime(q))
        ps.append((d, v))
    top = max(ps)
    rest = [p for p in ps if p is not top]
    want = frac * n - top[1].bit_length()
    # subset sums of the rest's bit counts (dynamic programming)
    reach = {0: []}
    for i, (d, v) in enumerate(rest):
        b = v.bit_length()
        for t, sel in list(reach.items()):
            if t + b not in reach:
                reach[t + b] = sel + [i]
    best = min(reach, key=lambda t: abs(t - want))
    N = top[1]
    for i in reach[best]:
        N *= rest[i][1]
    return N


def pick(n0, sg, frac):
    """the n near n0 with the same solo L_F whose input comes closest to
    FRAC; returns (n, N)"""
    smin = 4 if sg < 0 else 5
    L0 = (n0 + smin + 31) // 32
    best = None
    for n in range(n0 - 24, n0 + 25):
        if (n + smin + 31) // 32 != L0:
            continue
        N = input_n(n, sg, frac)
        e = abs(N.bit_length() / n - frac)
        if best is None or e < best[0] - 1e-9:
            best = (e, n, N)
    return best[1], best[2]


def run(args, N):
    lf = open(LOCK, "a") if LOCK else None
    try:
        if lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
        return subprocess.run([ECM] + args, input="%d\n" % N, text=True,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT).stdout
    finally:
        if lf:
            lf.close()


def s1_ms(out):
    m = re.search(r"Computing (\d+) Step 1 took \d+ms of CPU time / "
                  r"(\d+)ms of GPU time", out)
    return (float(m.group(2)) / int(m.group(1)), int(m.group(1))) if m \
        else (None, None)


def main():
    print("n\tsign\tbits\tfrac\tL_F\tcurves_sp\tms_sp\tcurves_gen\tms_gen"
          "\tspeedup\tdefault")
    for n0, sg in CASES:
        for frac in FRACS:
            n, N = pick(n0, sg, frac)
            b2 = str(n if sg > 0 else -n)
            base = ["-gpu", "-v", "-sigma", "4:1000"]
            sp = [s1_ms(run(base + ["-base2", b2, B1, "0"], N))
                  for _ in range(REPS)]
            ge = [s1_ms(run(base + ["-nobase2", B1, "0"], N))
                  for _ in range(REPS)]
            d = run(base + ["1000", "0"], N)
            m = re.search(r"GPU: stage 1 (modulo 2\^\d+[-+]1 \(special-form"
                          r" arithmetic, ([\d.]+)x|with generic arithmetic"
                          r".*?([\d.]+)x slower)", d)
            dflt = ("special %sx" % m.group(2) if m and m.group(2)
                    else "generic (sp %sx slower)" % m.group(3) if m
                    else "?")
            tsp = statistics.median(x[0] for x in sp if x[0] is not None)
            tge = statistics.median(x[0] for x in ge if x[0] is not None)
            smin = 4 if sg < 0 else 5
            print("%d\t%+d\t%d\t%.3f\t%d\t%d\t%.4f\t%d\t%.4f\t%.3f\t%s" % (
                n, sg, N.bit_length(), N.bit_length() / n,
                (n + smin + 31) // 32, sp[0][1], tsp, ge[0][1], tge,
                tge / tsp, dflt), flush=True)


if __name__ == "__main__":
    main()
