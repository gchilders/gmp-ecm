#!/usr/bin/env python3
"""make_special.py -- one-off generator of gpu_dev/check/special.tsv and
planted_sp.tsv, the special-form inputs (N dividing 2^n - 1 or 2^n + 1)
of check.py's "special" part (entry H of PERF_LOG.md).  Deterministic:
rerunning it writes the same files.

special.tsv, one row per input: n, sign (-1 / +1), L_F (solo limbs of the
special kernel, 0 if there is none: n above 1019 / 1020), s = 32 L_F - n,
bits, a note, N.  N is 2^n + sign without its prime factors below 2^20
("full"), or a product of cyclotomic factors Phi_d(2) of 2^n + sign
(the largest one included) with about FRAC of its bits ("fraction"); then
every factor that one of the check's curves finds is removed (strip_curves:
-param 4, sigma 4:1000 .. 4:1031 and 4:2000 .. 4:2031, B1 = 20000 stage 1,
as check.py runs them, found with the CPU), so that their residues can be
compared (ecm saves none for an input of which it found a factor).
Usage: make_special.py ECM; "make_special.py planted ECM" writes
planted_sp.tsv (below)."""
import os, re, subprocess, sys
import gmpy2
from gmpy2 import mpz

HERE = os.path.dirname(os.path.abspath(__file__))

# (n, sign, fraction or None): fold limb L-1 and L-2 (s >= 32: n = 0,
# 29..31 mod 32), both signs, odd and even L_F from 5 to 32 (n = 137,
# 158, 209: 2^n -/+ 1 with two or more prime factors above 2^62), s at its
# minimum (4 / 5), one input above the solo kernels; a cofactor for the
# default path (0.63 of the bits after the stripping: generic wins)
CASES = [(137, -1, None), (158, 1, None), (209, 1, None),
         (317, 1, None), (499, -1, None), (512, 1, None),
         (542, -1, None), (543, 1, None), (700, -1, None), (703, 1, None),
         (767, -1, None), (800, 1, None), (931, 1, None), (989, -1, None),
         (1000, -1, None), (1019, 1, None), (1020, -1, None),
         (1021, -1, None),
         (720, 1, 0.95)]
SIGMAS = list(range(1000, 1032)) + list(range(2000, 2032))
B1 = 20000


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
    """the cyclotomic number Phi_d(2)"""
    num, den = mpz(1), mpz(1)
    for e in range(1, d + 1):
        if d % e == 0:
            m = mobius(d // e)
            if m == 1:
                num *= (mpz(1) << e) - 1
            elif m == -1:
                den *= (mpz(1) << e) - 1
    return num // den


def special_n(n, sg, frac):
    if frac is None:
        N = (mpz(1) << n) + sg
    else:
        if sg < 0:
            ds = [d for d in range(1, n + 1) if n % d == 0]
        else:
            ds = [d for d in range(1, 2 * n + 1) if (2 * n) % d == 0
                  and n % d != 0]
        ps = sorted(((d, phi2(d)) for d in ds), reverse=True)
        N = ps[0][1]
        for d, v in ps[1:]:
            if (N * v).bit_length() <= frac * n:
                N *= v
    p = 2
    while p < (1 << 20):
        while N % p == 0:
            N //= p
        p = int(gmpy2.next_prime(p))
    return N


def strip_curves(N, ecm_path):
    """N without the factors that the check's curves find (see the top)"""
    for s in SIGMAS:
        while True:
            out = subprocess.run([ecm_path, "-param", "4", "-sigma",
                                  "4:%d" % s, str(B1), "0"],
                                 input="%d\n" % N, text=True,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT).stdout
            m = re.search(r"Factor found in step 1: (\d+)", out)
            if not m:
                break
            f = int(m.group(1))
            if f >= N:
                f = gmpy2.gcd(N, f)
            if not 1 < f < N:
                break
            N //= f
    return N


def solo_L(n, sg):
    smin = 4 if sg < 0 else 5
    L = (n + smin + 31) // 32
    return L if L <= 32 else 0


# planted factors (planted_sp.tsv): N = 2^n + sign without its prime
# factors below 10^6 and the other small factors CPU ecm found (B1 =
# 20000, 160 curves), which keeps p, with a stage-1, a polynomial
# stage-2 and a BSGS stage-2 finder from find_planted.py's -param 4
# search (PARI point orders, confirmed by the CPU's ecm -param 4)
PLANTED = [(709, -1, 1391646221255097953), (523, 1, 62802266052329939)]


def planted_n(n, sg, p):
    N = (mpz(1) << n) + sg
    q = 2
    while q < 10**6:
        while N % q == 0:
            N //= q
        q = int(gmpy2.next_prime(q))
    for f in (216868921, 58052548129, 11694270587, 83207209,
              4736556587591401):
        while N % f == 0:
            N //= f
    assert N % p == 0
    return N


def make_planted(ecm_path):
    sys.argv = [sys.argv[0], ecm_path]
    os.environ["PARAM"] = "4"
    sys.path.insert(0, HERE)
    import find_planted
    rows = []
    for n, sg, p in PLANTED:
        N = planted_n(n, sg, p)
        rows += find_planted.p4_rows(sg * n, int(N), p, True)
    with open(os.path.join(HERE, "planted_sp.tsv"), "w") as f:
        f.write("# sign*n\tN\tp\tB1\twindow_start\tsigma\tstep\tpath\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "planted":
        make_planted(sys.argv[2])
        return
    ecm_path = sys.argv[1]
    with open(os.path.join(HERE, "special.tsv"), "w") as f:
        f.write("# n\tsign\tL_F\ts\tbits\tnote\tN\n")
        for n, sg, frac in CASES:
            N = strip_curves(special_n(n, sg, frac), ecm_path)
            L = solo_L(n, sg)
            note = "full" if frac is None else "fraction%.2f" % (
                N.bit_length() / n)
            f.write("%d\t%d\t%d\t%d\t%d\t%s\t%d\n" % (
                n, sg, L, 32 * L - n if L else 0, N.bit_length(), note, N))
            f.flush()


if __name__ == "__main__":
    main()
